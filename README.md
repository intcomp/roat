# RFSQ-OAT

Two-stage residual finite scalar quantization for OAT action tokenization, with
paired autoregressive generation and self-conditioned prefix training on
LIBERO-10 N500.

- `oat/` points to [upstream OAT](https://github.com/Chaoqi-LIU/oat/tree/4bb0c01611c5b1ec8a6268cb376aca2cb519c881).
- `rfsq.py` implements the tokenizer extension and loads its EMA checkpoints.
- `policy.py` implements paired generation and the fixed 25% self-conditioned
  training rule. One draw determines the prefix source for both IDs of a pair.
- `config/` contains the two training recipes and inherits their common
  training and LIBERO settings from OAT.

## Setup

Run from the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.10.

```bash
git submodule update --init --recursive
uv sync --project oat --locked --python 3.10
```

Download the [LIBERO-10 N500 Zarr dataset](https://huggingface.co/datasets/chaoqi-liu/libero10_N500.zarr/resolve/main/libero10_N500.zarr.zip?download=true)
and extract it to `data/libero/libero10_N500.zarr` or set `LIBERO_ZARR` to its path.
The entry points configure LIBERO's local asset paths on first use. The default
simulator backend is EGL.

## Training

```bash
oat/.venv/bin/python train.py --config-name train_rfsq_oattok
oat/.venv/bin/python train.py --config-name train_rfsq_pair_scp_p025 \
  policy.action_tokenizer.checkpoint=/path/to/ep-0890_mse-0.001.ckpt
```

Use the tokenizer checkpoint from epoch 890 to reproduce the reference policy
training recipe. The policy freezes the tokenizer weights and uses its EMA state.
The policy recipe runs rollouts at epochs 50, 100, and so on. Hydra writes
checkpoints and metrics under `output/`. W&B logging starts in disabled mode.

## Evaluation

```bash
oat/.venv/bin/python eval.py --checkpoint /path/to/policy.ckpt \
  --tokenizer-checkpoint /path/to/tokenizer.ckpt \
  --output output/eval --pairs 8
```

A budget of `K` pairs generates `2K` discrete tokens. Evaluation uses the
checkpoint's LIBERO runner settings. Use `--episodes 1` for an end-to-end
simulator check. Existing checkpoints use OAT's dill format.
