# FIRM

**FIRM: Fine-Grained Intra-Token Representation of Masks for Remote Sensing Reasoning Segmentation**

[![arXiv](https://img.shields.io/badge/arXiv-2608.13980-b31b1b.svg)](https://arxiv.org/abs/2608.13980)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Note:** This repository is the code used in the paper. We are reorganizing it, and a cleaner, better-documented version will be released in a future update.

## Overview

FIRM represents each compressed visual token with an `r × r` binary sub-cell mask code, then refines the decoded structural field with a lightweight continuous renderer. The method targets fine-grained reasoning and referring segmentation in remote-sensing images.

<p align="center">
  <img src="assets/framework.png" alt="Overview of the FIRM pipeline" width="95%">
</p>

The code includes training and evaluation entry points, dataset loaders, model components, and configurations for five benchmarks.

## Model and datasets

The configurations use Qwen3-VL-4B-Instruct at `models/Qwen3-VL-4B-Instruct` by default. Put the model at that path or change `model.base_model` in the configuration.

Each dataset configuration inherits shared defaults from `configs/default.yaml`.

| Configuration | Dataset | Default data path |
| --- | --- | --- |
| `configs/lasers.yaml` | LaSeRS | `data/LaSeRS` |
| `configs/drseg.yaml` | DRSeg | `data/DRSeg` |
| `configs/earthreason.yaml` | EarthReason | `data/EarthReason` |
| `configs/risbench.yaml` | RISBench | `data/RISBench_dataset` |
| `configs/rrsis.yaml` | RRSIS-D | `data/RRSIS-D/rrsis/RRSIS-D` |

Model weights and datasets come from their original sources. Edit the paths and `gpu.ids` in the YAML files to match your setup.

## Training

Run from the repository root:

```bash
python scripts/train.py --config configs/lasers.yaml
```

Use another configuration for a different dataset.

## Evaluation

```bash
python scripts/eval.py --config configs/lasers.yaml --checkpoint outputs/run_name --split all
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{tang2026firm,
  title   = {FIRM: Fine-Grained Intra-Token Representation of Masks for Remote Sensing Reasoning Segmentation},
  author  = {Tang, Weidong and Li, Kaiyu and Wang, Yikai and Wu, Yanan and Gan, Haotian and Wang, Shihong and Cao, Xiangyong},
  journal = {arXiv preprint arXiv:2608.13980},
  year    = {2026}
}
```

## License

The source code is released under the MIT License. See [LICENSE](LICENSE). Datasets, pretrained model weights, and other third-party materials may have separate terms.
