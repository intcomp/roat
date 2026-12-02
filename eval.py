import argparse
import json
from pathlib import Path

import dill
import hydra
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf, open_dict

from train import setup


def main():
    parser = argparse.ArgumentParser(description="Evaluate a paired RFSQ policy on LIBERO-10.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer-checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pairs", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")

    setup()
    from oat.common.hydra_util import register_new_resolvers

    register_new_resolvers()
    with args.checkpoint.open("rb") as file:
        payload = torch.load(file, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    set_seed(int(cfg.seed))
    with open_dict(cfg.policy):
        cfg.policy._target_ = "policy.RFSQPairOATPolicy"
        cfg.policy.pop("self_conditioned_prefix", None)
    cfg.policy.action_tokenizer._target_ = "rfsq.RFSQTokenizer.from_checkpoint"
    if args.tokenizer_checkpoint is not None:
        cfg.policy.action_tokenizer.checkpoint = str(args.tokenizer_checkpoint)
    policy = hydra.utils.instantiate(cfg.policy)
    state_key = "ema_model" if cfg.training.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][state_key])
    del payload
    policy.to(args.device).eval()

    runner_cfg = OmegaConf.to_container(cfg.task.policy.env_runner, resolve=True)
    runner_cfg["_target_"] = "oat.env_runner.libero_runner.LiberoRunner"
    if args.episodes is not None:
        runner_cfg["n_test"] = args.episodes
        runner_cfg["n_test_vis"] = min(args.episodes, runner_cfg["n_test_vis"])
    args.output.mkdir(parents=True, exist_ok=False)
    runner = hydra.utils.instantiate(runner_cfg, output_dir=str(args.output))
    try:
        result = runner.run(policy, use_k_tokens=args.pairs)
    finally:
        runner.close()
    result = {key: str(value._path) if hasattr(value, "_path") else float(value)
              for key, value in result.items()}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Mean success rate = {result['mean_success_rate']:.3f}")


if __name__ == "__main__":
    main()
