# Residual Ordered Action Tokenization (ROAT)

Official implementation of **Residual Ordered Action Tokenization**.

[![arXiv Paper](https://img.shields.io/badge/arXiv%20Paper-B31B1B)](https://arxiv.org/abs/2612.00919)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face%20Checkpoints-FFD21E?logo=huggingface)](https://huggingface.co/yangzhixing/ROAT-LIBERO-Checkpoints)
[![Hugging Face Datasets](https://img.shields.io/badge/Hugging%20Face%20Datasets-FFD21E?logo=huggingface)](https://huggingface.co/datasets/yangzhixing/ROAT-DATASETS)

## Overview

Ordered Action Tokenization (OAT) reconstructs full action chunks from token
prefixes. Its single finite scalar quantization (FSQ) code per latent position
can discard fine action details. **ROAT** adds residual refinement to recover
those details while keeping the vocabulary size fixed and preserving anytime
prefix decoding.

- **Affine Residual Quantization** learns an affine map that aligns residuals
  with the shared FSQ grid. The inverse map converts the second-stage quantized
  vector into a correction that is added to the base vector.
- **Interleaved Pair Modeling** keeps or masks complete latent positions during
  tokenizer training. The policy predicts each residual code immediately after
  its base code, so every prefix of complete pairs can decode a full action chunk.

## Main Results

At eight latent positions, ROAT improves average closed-loop success by **9.5
percentage points** over OAT across four simulation benchmarks. The table shows
success rates as mean ± standard error over five seeds, with 50 episodes per task
per seed. OAT-8 generates 8 tokens and ROAT-8 generates 8 pairs (16 tokens).
[Paper, Table 1](https://arxiv.org/pdf/2612.00919#page=8)

| Method | LIBERO | RoboMimic | MetaWorld | MimicGen |
| --- | ---: | ---: | ---: | ---: |
| OAT-8 | 55.2 ± 0.5 | 64.4 ± 1.8 | 39.7 ± 1.7 | 31.9 ± 1.2 |
| ROAT-8 | **65.0 ± 0.3** | **70.4 ± 0.7** | **43.7 ± 1.1** | **50.1 ± 1.4** |

## Repository Layout

```text
├── oat/           # Upstream OAT pinned as a Git submodule
├── config/
│   ├── roat-tokenizer.yaml
│   └── roat-policy.yaml
├── rfsq.py        # Residual quantizer and OAT tokenizer extension
├── policy.py      # Paired autoregressive policy
├── workspace.py   # OAT training workspace and rollout schedule
├── train.py       # Hydra training entry point
└── eval.py        # LIBERO policy evaluation
```

## Installation

From the repository root, initialize OAT and its LIBERO submodule, then install
the locked dependencies with Python 3.10. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git submodule update --init --recursive
uv sync --project oat --locked --python 3.10
```

Download and extract LIBERO-10 N500 to `data/libero/libero10_N500.zarr`, or
set `LIBERO_ZARR` to the extracted Zarr directory.
[LIBERO-10 N500 dataset](https://huggingface.co/datasets/chaoqi-liu/libero10_N500.zarr/resolve/main/libero10_N500.zarr.zip?download=true)

See the [ROAT datasets on Hugging Face](https://huggingface.co/datasets/yangzhixing/ROAT-DATASETS) for available datasets.

The entry points configure LIBERO asset paths on first use and default to EGL
for rendering.

## LIBERO-10 Training

The configurations below use the LIBERO-10 N500 dataset.

### Tokenizer

```bash
oat/.venv/bin/python train.py --config-name roat-tokenizer
```

### Policy

```bash
oat/.venv/bin/python train.py --config-name roat-policy \
  policy.action_tokenizer.checkpoint=/path/to/tokenizer.ckpt
```

Pass the tokenizer checkpoint from the first stage to train the policy with
a frozen tokenizer. Hydra writes checkpoints and metrics under `output/`.

## Pretrained Checkpoints

Download the [ROAT LIBERO checkpoints](https://huggingface.co/yangzhixing/ROAT-LIBERO-Checkpoints) from Hugging Face. Pass the local checkpoint paths to the evaluation command below.

## LIBERO-10 Evaluation

```bash
oat/.venv/bin/python eval.py \
  --checkpoint /path/to/policy.ckpt \
  --tokenizer-checkpoint /path/to/tokenizer.ckpt \
  --output output/eval \
  --pairs 8
```

The paper evaluates 1, 2, 4, and 8 decoded latent positions. Set `--pairs`
to the corresponding budget. Evaluation uses the checkpoint's LIBERO runner
settings and writes `metrics.json` to the output directory.

## Acknowledgements

ROAT builds on the official OAT implementation and uses its LIBERO integration.
[OAT](https://github.com/Chaoqi-LIU/oat) · [Pinned revision](https://github.com/Chaoqi-LIU/oat/tree/4bb0c01611c5b1ec8a6268cb376aca2cb519c881)

## Citation

```bibtex
@misc{zhao2026roat,
  title         = {Residual Ordered Action Tokenization},
  author        = {Zhao, Kai and Yang, Zhixing and Wu, Qihua and Lei, Yaying and He, Pudu and Jiang, Haoran and Yang, Enquan and Yuan, Wubang and Fan, DengPing and Zeng, Dan},
  year          = {2026},
  eprint        = {2612.00919},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.00919}
}
```
