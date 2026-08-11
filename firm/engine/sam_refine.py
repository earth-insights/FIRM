"""Batched SAM mask refinement for inference."""

from __future__ import annotations

import contextlib
import glob
import os

import numpy as np
import torch

def compute_logits_from_mask(mask: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Convert a binary mask to ``(1, 256, 256)`` SAM input logits."""
    from segment_anything.utils.transforms import ResizeLongestSide

    logits = np.zeros(mask.shape, dtype="float32")
    logits[mask == 1] = 1
    logits[mask == 0] = 0

    expected_shape = (256, 256)
    if logits.shape == expected_shape:
        logits = logits * 255.0
    elif logits.shape[0] == logits.shape[1]:
        trafo = ResizeLongestSide(expected_shape[0])
        logits = trafo.apply_image(logits[..., None])
    else:
        trafo = ResizeLongestSide(expected_shape[0])
        logits = trafo.apply_image(logits[..., None])
        h, w = logits.shape
        padh = expected_shape[0] - h
        padw = expected_shape[1] - w
        logits = np.pad(logits, ((0, padh), (0, padw)), mode="constant", constant_values=-1)

    logits = logits / 255.0
    logits[logits >= 1] = 1 - eps
    logits[logits == 0] = eps
    logits[logits == -1] = 0
    logits = np.log(logits / (1 - logits))
    logits = logits[None]
    assert logits.shape == (1, 256, 256), f"{logits.shape}"
    return logits.astype(np.float32)


def masks_sample_points(mask: torch.Tensor, k: int = 10, generator=None):
    """Sample foreground and background prompt points from ``mask``."""
    masks = mask.unsqueeze(0)
    h, w = masks.shape[-2:]
    yy = torch.arange(0, h, dtype=torch.float)
    xx = torch.arange(0, w, dtype=torch.float)
    yy, xx = torch.meshgrid(yy, xx, indexing="ij")
    yy = yy.to(masks)
    xx = xx.to(masks)

    def _sample(select_mask):
        x_idx = torch.masked_select(xx, select_mask)
        y_idx = torch.masked_select(yy, select_mask)
        if x_idx.numel() == 0:
            return torch.zeros((0, 2))
        perm = torch.randperm(x_idx.size(0), generator=generator)
        idx = perm[:k]
        return torch.cat((x_idx[idx][:, None], y_idx[idx][:, None]), dim=1)

    samples_pos = _sample(masks[0] > 0.5)
    samples_neg = _sample(masks[0] < 0.5)
    point_labels = np.concatenate(
        [np.ones(len(samples_pos), dtype="uint8"), np.zeros(len(samples_neg), dtype="uint8")],
        axis=0,
    )
    point_coords = np.concatenate(
        [samples_pos.cpu().numpy(), samples_neg.cpu().numpy()], axis=0
    ).astype("float64")
    return point_coords, point_labels


def _infer_model_type(checkpoint: str) -> str:
    name = os.path.basename(checkpoint).lower()
    if "vit_b" in name or "vit-b" in name:
        return "vit_b"
    if "vit_l" in name or "vit-l" in name:
        return "vit_l"
    return "vit_h"


def _resolve_checkpoint(path: str) -> str:
    """Accept a .pth file or a directory containing exactly the .pth; fail-fast."""
    if not path:
        raise FileNotFoundError(
            "eval.use_sam=true but eval.sam_checkpoint is empty. Set it to a SAM "
            ".pth (or its directory), or disable eval.use_sam."
        )
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, "*.pth")))
        if not cands:
            raise FileNotFoundError(f"No SAM .pth checkpoint found in directory {path!r}.")
        return cands[0]
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"eval.use_sam=true but sam_checkpoint not found: {path!r}. Set "
            "eval.sam_checkpoint to a valid SAM .pth (or its dir) or disable use_sam."
        )
    return path


class SAMRefiner:
    """Lazy batched mask-input SAM refiner."""

    def __init__(self, checkpoint: str, device: str = "cuda", *, batch_size: int = 48,
                 sample_points: bool = True, num_points: int = 10, refine_iters: int = 3,
                 model_type: str | None = None, seed: int = 42):
        self.checkpoint = _resolve_checkpoint(checkpoint)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.sample_points = bool(sample_points)
        self.num_points = max(1, int(num_points))
        self.refine_iters = max(1, int(refine_iters))
        self.model_type = model_type or _infer_model_type(self.checkpoint)
        self.seed = int(seed)
        self.sam = None
        self.transform = None

    def _ensure_loaded(self) -> None:
        if self.sam is not None:
            return
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide

        sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
        sam.to(self.device).eval()
        self.sam = sam
        self.transform = ResizeLongestSide(sam.image_encoder.img_size)

    @property
    def _use_amp(self) -> bool:
        return "cuda" in str(self.device)

    def _amp(self):
        if self._use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _prepare_prompt(self, pred_mask: np.ndarray, generator=None):
        """Prepare a deterministic prompt or ``None`` for an empty mask."""
        m = (pred_mask > 0).astype(np.uint8)
        if int(m.sum()) == 0:
            return None
        mask_input = compute_logits_from_mask(m)
        coords = labels = None
        if self.sample_points:
            coords, labels = masks_sample_points(torch.from_numpy(m).float(),
                                                 k=self.num_points, generator=generator)
            if coords.shape[0] == 0:
                coords = labels = None
        return (mask_input, coords, labels)

    @torch.no_grad()
    def refine_units(self, units, progress=None):
        """Refine ``(image_rgb, pred_mask)`` units in input order."""
        self._ensure_loaded()
        # Do not perturb the training process's global RNG.
        gen = torch.Generator()
        gen.manual_seed(self.seed)

        n = len(units)
        out: list = [None] * n
        prompts: list = [None] * n
        for i, (_, pred) in enumerate(units):
            prompts[i] = self._prepare_prompt(pred, generator=gen)

        active = []
        for i, (_, pred) in enumerate(units):
            if prompts[i] is None:
                out[i] = np.zeros(pred.shape, dtype=np.uint8)
                if progress is not None:
                    progress(1)
            else:
                active.append(i)

        start = 0
        while start < len(active):
            self._run_chunk(active[start:start + self.batch_size], units, prompts, out, progress)
            start += self.batch_size
        return out

    def _run_chunk(self, idxs, units, prompts, out, progress) -> None:
        """Process one batch; on CUDA OOM, recursively halve the batch."""
        if not idxs:
            return
        try:
            self._forward_chunk(idxs, units, prompts, out)
            if progress is not None:
                progress(len(idxs))
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
            if not is_oom:
                raise
            torch.cuda.empty_cache()
            if len(idxs) == 1:
                i = idxs[0]
                out[i] = np.zeros(units[i][1].shape, dtype=np.uint8)
                if progress is not None:
                    progress(1)
                return
            mid = len(idxs) // 2
            self._run_chunk(idxs[:mid], units, prompts, out, progress)
            self._run_chunk(idxs[mid:], units, prompts, out, progress)

    def _forward_chunk(self, idxs, units, prompts, out) -> None:
        sam = self.sam
        dev = self.device
        imgs = []
        metas = []
        for i in idxs:
            img_rgb, _ = units[i]
            mask_input, coords, labels = prompts[i]
            orig_size = (int(img_rgb.shape[0]), int(img_rgb.shape[1]))
            img_t = self.transform.apply_image(img_rgb)
            img_t = torch.as_tensor(img_t, device=dev).permute(2, 0, 1).contiguous().float()
            input_size = (int(img_t.shape[-2]), int(img_t.shape[-1]))
            imgs.append(sam.preprocess(img_t))
            mi = torch.as_tensor(mask_input, dtype=torch.float, device=dev)[None]
            if coords is not None:
                c = self.transform.apply_coords(coords, orig_size)
                c = torch.as_tensor(c, dtype=torch.float, device=dev)[None]
                l = torch.as_tensor(labels, dtype=torch.int, device=dev)[None]
            else:
                c = l = None
            metas.append((input_size, orig_size, mi, c, l))

        batch = torch.stack(imgs, dim=0)
        with self._amp():
            embeddings = sam.image_encoder(batch)
            pe = sam.prompt_encoder.get_dense_pe()
            for bi, i in enumerate(idxs):
                input_size, orig_size, mi, c, l = metas[bi]
                points = (c, l) if c is not None else None
                mask_in = mi
                low_res = None
                for _ in range(self.refine_iters):
                    sparse, dense = sam.prompt_encoder(points=points, boxes=None, masks=mask_in)
                    low_res, _ = sam.mask_decoder(
                        image_embeddings=embeddings[bi:bi + 1],
                        image_pe=pe,
                        sparse_prompt_embeddings=sparse,
                        dense_prompt_embeddings=dense,
                        multimask_output=False,
                    )
                    mask_in = low_res
                masks = sam.postprocess_masks(low_res, input_size, orig_size)
                out[i] = (masks[0, 0] > sam.mask_threshold).to(torch.uint8).cpu().numpy()
        del batch, embeddings
