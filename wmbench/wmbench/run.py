"""Command line entry point (same stages as the notebook).

    python -m wmbench.run --run-root /content/drive/MyDrive/wmbench_runs/exp1 \
        --stage attack --method trustmark --preset full \
        --videoseal-repo /content/videoseal --cache /content/drive/MyDrive/wmbench_cache
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--stage", choices=["data", "prompts", "embed", "generate", "attack"], required=True)
    ap.add_argument("--method", default=None)
    ap.add_argument("--preset", default="full")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache", default=None, help="persistent cache dir (HF/torch/checkpoints)")
    ap.add_argument("--videoseal-repo", default=None)
    ap.add_argument("--no-neg", action="store_true")
    a = ap.parse_args(argv)

    from .utils import setup_cache_dirs

    if a.cache:
        setup_cache_dirs(a.cache)
    from .config import chains_for, load_config, method_kwargs
    from . import data, pipeline
    from .methods import build_method

    cfg = load_config(a.config)
    if a.stage == "data":
        data.prepare_covers(a.run_root, cfg["data"]["n_covers"], cfg["data"]["n_donors"], cfg["data"]["size"])
        return
    if a.stage == "prompts":
        data.prepare_prompts(a.run_root, cfg["data"]["n_prompts"])
        return
    cache = Path(a.cache) if a.cache else None
    paths = {"videoseal_repo": a.videoseal_repo,
             "videoseal_cache": str(cache / "videoseal") if cache else None,
             "baseline_dir": str(cache / "wm_torchscript") if cache else None}
    method = build_method(a.method, paths, **method_kwargs(cfg, a.method))
    if a.stage == "embed":
        pipeline.embed_posthoc(method, a.run_root, a.limit)
    elif a.stage == "generate":
        pipeline.generate(method, a.run_root, a.limit)
    else:
        pipeline.attack_detect(method, a.run_root, chains_for(cfg, a.preset), a.limit, include_neg=not a.no_neg)


if __name__ == "__main__":
    main()
