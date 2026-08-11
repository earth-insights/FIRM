"""Compression-aligned binary sub-block codebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import DEFAULT_CODEBOOK_R, codebook_size, make_code_tokens


def _bits_of(value: int, r: int = DEFAULT_CODEBOOK_R) -> tuple[int, ...]:
    """Return row-major bits, most significant first."""
    n_bits = r * r
    return tuple((value >> (n_bits - 1 - m)) & 1 for m in range(n_bits))


def encode_block(block: np.ndarray, r: int = DEFAULT_CODEBOOK_R) -> int:
    """Encode an ``r x r`` binary block in row-major MSB-first order."""
    n_bits = r * r
    value = 0
    for m in range(n_bits):
        value |= int(block[m // r, m % r]) << (n_bits - 1 - m)
    return value


def decode_value(value: int, r: int = DEFAULT_CODEBOOK_R) -> np.ndarray:
    """Decode a code value into its ``r x r`` {0,1} pattern (inverse of encode)."""
    return np.array(_bits_of(value, r), dtype=np.uint8).reshape(r, r)


@dataclass
class Codebook:
    """Tokenizer ids and fixed lookup tables indexed by code value."""

    token_ids: list[int]
    bit_table: torch.Tensor
    hamming_table: torch.Tensor
    decode_table: torch.Tensor
    r: int = DEFAULT_CODEBOOK_R

    @property
    def size(self) -> int:
        return len(self.token_ids)

    @property
    def background_value(self) -> int:
        return 0

    def to(self, device: torch.device | str) -> "Codebook":
        self.bit_table = self.bit_table.to(device)
        self.hamming_table = self.hamming_table.to(device)
        self.decode_table = self.decode_table.to(device)
        return self


def _build_bit_table(r: int = DEFAULT_CODEBOOK_R) -> np.ndarray:
    size = codebook_size(r)
    return np.array([_bits_of(v, r) for v in range(size)], dtype=np.float32)


def _build_hamming_table(r: int = DEFAULT_CODEBOOK_R) -> np.ndarray:
    bits = _build_bit_table(r)
    diff = np.abs(bits[:, None, :] - bits[None, :, :]).sum(-1)
    return diff.astype(np.float32)


def _build_decode_table(r: int = DEFAULT_CODEBOOK_R) -> np.ndarray:
    size = codebook_size(r)
    return np.stack([decode_value(v, r) for v in range(size)], axis=0)


def build_codebook(tokenizer, r: int = DEFAULT_CODEBOOK_R) -> Codebook:
    """Resolve code-token ids and build fixed lookup tables."""
    tokens = make_code_tokens(r)
    token_ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
    unk = tokenizer.unk_token_id
    for tok, tid in zip(tokens, token_ids):
        if tid is None or tid == unk:
            raise ValueError(
                f"Code token {tok!r} is not registered in the tokenizer "
                f"(got id={tid}). Call add_special_tokens first."
            )
    return Codebook(
        token_ids=token_ids,
        bit_table=torch.from_numpy(_build_bit_table(r)),
        hamming_table=torch.from_numpy(_build_hamming_table(r)),
        decode_table=torch.from_numpy(_build_decode_table(r)),
        r=r,
    )


def build_code_label_plane(y_label: np.ndarray, r: int = DEFAULT_CODEBOOK_R) -> np.ndarray:
    """Fold an ``(Hy, Wy)`` binary map into an ``(Hy/r, Wy/r)`` code plane."""
    hy, wy = y_label.shape
    assert hy % r == 0 and wy % r == 0, f"({hy},{wy}) not divisible by r={r}"
    hc, wc = hy // r, wy // r
    blocks = y_label.reshape(hc, r, wc, r).transpose(0, 2, 1, 3)
    if r == 2:
        codes = (
            (blocks[:, :, 0, 0].astype(np.int64) << 3)
            | (blocks[:, :, 0, 1].astype(np.int64) << 2)
            | (blocks[:, :, 1, 0].astype(np.int64) << 1)
            | (blocks[:, :, 1, 1].astype(np.int64))
        )
        return codes
    n_bits = r * r
    codes = np.zeros((hc, wc), dtype=np.int64)
    flat = blocks.reshape(hc, wc, n_bits)
    for m in range(n_bits):
        codes |= flat[:, :, m].astype(np.int64) << (n_bits - 1 - m)
    return codes
