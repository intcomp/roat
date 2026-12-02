import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def setup():
    oat_root = ROOT / "oat"
    libero_root = oat_root / "third_party" / "LIBERO"
    if not (oat_root / "oat" / "config").is_dir() or not (libero_root / "libero").is_dir():
        raise SystemExit("Run git submodule update --init --recursive first.")
    sys.path[:0] = [str(oat_root), str(libero_root)]
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / ".libero"))
    libero_config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    if not libero_config.exists() and libero_config.parent == ROOT / ".libero":
        from omegaconf import OmegaConf

        benchmark = libero_root / "libero" / "libero"
        libero_config.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            {
                "benchmark_root": str(benchmark),
                "bddl_files": str(benchmark / "bddl_files"),
                "init_states": str(benchmark / "init_files"),
                "datasets": str(libero_root / "libero" / "datasets"),
                "assets": str(benchmark / "assets"),
            },
            libero_config,
        )


if __name__ == "__main__":
    import hydra
    from omegaconf import OmegaConf

    os.chdir(ROOT)
    setup()
    from oat.common.hydra_util import register_new_resolvers

    register_new_resolvers()

    @hydra.main(version_base=None, config_path="config")
    def main(cfg):
        OmegaConf.resolve(cfg)
        workspace = hydra.utils.get_class(cfg._target_)(cfg)
        workspace.run()

    main()
