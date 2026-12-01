"""Local runner (Windows/Linux, own GPU). Everything is stored under --root
(default: $WMBENCH_ROOT, else <repository>/work):

    <root>/runs/<exp>/   data/ wm/ neg/ meta/ results/ calibration/ analysis/
    <root>/cache/        hf/ (Stable Diffusion etc.), wm_torchscript/, videoseal/, coco/, syncseal/
    <root>/videoseal/    clone of facebookresearch/videoseal

Examples (from the wmbench folder):
    python run_local.py data                              # covers, donors, prompts (once)
    python run_local.py posthoc videoseal trustmark --limit 50
    python run_local.py posthoc all                       # every post-hoc method, full grid
    python run_local.py calibrate guidance_vs --n 8
    python run_local.py repro --set wm_scale=500          # Guidance paper claim (G-VS vs VS)
    python run_local.py gen treering --limit 100          # generate + attack (lite grid for inversion methods)
    python run_local.py progress
    python run_local.py analyze                           # tables + figures -> runs/<exp>/analysis/

Every stage writes to disk as it goes and skips finished work, so Ctrl+C / crashes lose nothing.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

POSTHOC_ALL = ["videoseal", "pixelseal", "trustmark", "wam", "hidden", "mbrs", "cin", "dwtdct"]
INVERSION_METHODS = {"treering", "gaussian_shading"}

GUIDANCE_GRID = [dict(wm_scale=250), dict(wm_scale=500), dict(wm_scale=1000)]


def parse_set(items: list[str] | None) -> dict:
    """['eta=100', 'reps=48', 'model_id=foo'] -> {'eta': 100, 'reps': 48, 'model_id': 'foo'}"""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


class Env:
    def __init__(self, root: str, exp: str, config: str | None):
        self.root = Path(root)
        self.run = self.root / "runs" / exp
        self.cache = self.root / "cache"
        self.videoseal = self.root / "videoseal"
        for p in (self.run, self.cache):
            p.mkdir(parents=True, exist_ok=True)

        from wmbench.utils import setup_cache_dirs

        setup_cache_dirs(self.cache)  # HF_HOME / TORCH_HOME on the local disk, before importing diffusers
        from wmbench.config import load_config

        self.cfg = load_config(config)
        self.paths = {
            "videoseal_repo": str(self.videoseal),
            "videoseal_cache": str(self.cache / "videoseal"),
            "baseline_dir": str(self.cache / "wm_torchscript"),
        }

    def ensure_assets(self, need_videoseal: bool):
        if need_videoseal and not (self.videoseal / "videoseal").exists():
            import subprocess

            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/videoseal",
                            str(self.videoseal)], check=True)

    def kwargs(self, name: str, extra: dict | None = None) -> dict:
        from wmbench.config import method_kwargs

        return {**method_kwargs(self.cfg, name), **(extra or {})}


def free():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_data(env: Env, a):
    from wmbench import data

    d = env.cfg["data"]
    data.prepare_covers(env.run, d["n_covers"], d["n_donors"], d["size"], scratch=str(env.cache / "coco"))
    data.prepare_prompts(env.run, d["n_prompts"])


def cmd_posthoc(env: Env, a):
    from wmbench import pipeline
    from wmbench.config import chains_for
    from wmbench.methods import build_method

    names = POSTHOC_ALL if a.methods == ["all"] else a.methods
    env.ensure_assets(need_videoseal=any(n != "dwtdct" for n in names))
    chains = chains_for(env.cfg, a.preset or "full")
    for name in names:
        print(f"\n=== {name} ===")
        m = build_method(name, env.paths, **env.kwargs(name, parse_set(a.set)))
        pipeline.embed_posthoc(m, env.run, limit=a.limit)
        pipeline.attack_detect(m, env.run, chains, limit=a.limit, include_neg=not a.no_neg, **detect_opts(env, a))
        del m
        free()
        show_progress(env, [name])


def cmd_gen(env: Env, a):
    from wmbench import pipeline
    from wmbench.config import chains_for
    from wmbench.methods import build_method

    env.ensure_assets(need_videoseal=a.method == "guidance_vs")
    preset = a.preset or ("lite" if a.method in INVERSION_METHODS else "full")
    m = build_method(a.method, env.paths, **env.kwargs(a.method, parse_set(a.set)))
    if not a.skip_generate:
        pipeline.generate(m, env.run, limit=a.limit)
    if not a.skip_attack:
        pipeline.attack_detect(m, env.run, chains_for(env.cfg, preset), limit=a.limit, include_neg=not a.no_neg,
                               **detect_opts(env, a))
    show_progress(env, [a.method])


NEGPOOL_CHAINS = [[], [{"name": "crop_mask", "keep": 0.5, "position": "random"}],
                  [{"name": "pad", "frac": 0.05, "fill": 255}], [{"name": "shift", "dx": 4}],
                  [{"name": "crop", "keep": 0.5, "position": "random"}]]


def cmd_negpool(env: Env, a):
    from wmbench import pipeline
    from wmbench.methods import build_method

    names = POSTHOC_ALL if a.methods == ["all"] else a.methods
    env.ensure_assets(need_videoseal=True)
    for name in names:
        m = build_method(name, env.paths, **env.kwargs(name))
        pipeline.detect_pool(m, env.run, env.cache / "coco" / "val2017", NEGPOOL_CHAINS, n=a.n)
        del m
        free()


EXP_D_METHODS = ["cin", "mbrs", "dwtdct", "hidden", "trustmark", "wam", "videoseal", "pixelseal"]


def cmd_preprocess(env: Env, a):
    """Input-handling study (Exp D): resize / pad_tl / pad_center / autotrim / oracle_realign in front of each decoder,
    25 chains, 150 + 150 images per method (DWT-DCT 60 + 60). Uses existing assets only."""
    from wmbench.methods import build_method
    from wmbench.preprocess import run_preprocess_study

    names = EXP_D_METHODS if a.methods == ["all"] else a.methods
    for name in names:
        lim = a.limit if a.limit is not None else (60 if name == "dwtdct" else 150)
        print(f"\n=== {name} (input handling, {lim}+{lim}) ===", flush=True)
        m = build_method(name, env.paths, **env.kwargs(name))
        path = run_preprocess_study(m, env.run, limit=lim, neg_limit=lim, out_subdir=a.results_subdir)
        print(f"wrote {path}", flush=True)
        del m
        free()


def cmd_probe(env: Env, a):
    """GRN / spatial-logit probe of PixelSeal, VideoSeal and WAM (Exp I) -> runs/<exp>/analysis_exp_i/."""
    from wmbench.exp_i_pixelseal import run_probe

    env.ensure_assets(need_videoseal=True)
    run_probe(env.run, limit=a.limit, paths=env.paths)


def cmd_preprocess_reg(env: Env, a):
    """Exp D add-on: register each attacked image to its unwatermarked original before detection.
    Same 25 chains and images as Exp D (150 + 150 per method; DWT-DCT 60 + 60). Uses existing assets only."""
    from wmbench.methods import build_method
    from wmbench.preprocess import run_registration_study

    names = EXP_D_METHODS if a.methods == ["all"] else a.methods
    for name in names:
        lim = a.limit if a.limit is not None else (60 if name == "dwtdct" else 150)
        print(f"\n=== {name} (register_{a.kind}, {lim}+{lim}) ===", flush=True)
        m = build_method(name, env.paths, **env.kwargs(name))
        path = run_registration_study(m, env.run, kind=a.kind, limit=lim, neg_limit=lim,
                                      out_subdir=a.results_subdir)
        print(f"wrote {path}", flush=True)
        del m
        free()


def cmd_preprocess_sync(env: Env, a):
    """Exp D add-on: blind synchronization with SyncSeal (cache/syncseal/syncmodel.jit.pt) in front of each
    decoder. Same 25 chains and images as Exp D (150 + 150 per method; DWT-DCT 60 + 60)."""
    from wmbench.methods import build_method
    from wmbench.preprocess import run_sync_study
    from wmbench.syncseal import SyncSeal

    sync = SyncSeal(env.cache / "syncseal" / "syncmodel.jit.pt")
    names = EXP_D_METHODS if a.methods == ["all"] else a.methods
    for name in names:
        lim = a.limit if a.limit is not None else (60 if name == "dwtdct" else 150)
        print(f"\n=== {name} (SyncSeal, {lim}+{lim}) ===", flush=True)
        m = build_method(name, env.paths, **env.kwargs(name))
        path = run_sync_study(m, env.run, sync, limit=lim, neg_limit=lim, out_subdir=a.results_subdir)
        print(f"wrote {path}", flush=True)
        del m
        free()


SHAPE_CHAINS = [[{"name": "crop_rect", "keep": k, "aspect": r, "position": p}]
                for k in (0.5, 0.25) for r in (0.5, 2.0) for p in ("center", "random")]


def cmd_shape(env: Env, a):
    """Same-area, different-shape crops (1:2 and 2:1 strips; squares are the main `crop` chains).
    Watermarked images only: TPR uses the pooled clean-negative thresholds. Uses existing assets only."""
    from wmbench import pipeline
    from wmbench.methods import build_method

    names = EXP_D_METHODS if a.methods == ["all"] else a.methods
    for name in names:
        print(f"\n=== {name} (shape) ===", flush=True)
        m = build_method(name, env.paths, **env.kwargs(name))
        pipeline.attack_detect(m, env.run, SHAPE_CHAINS, limit=a.limit, include_neg=False,
                               results_dir=env.run / a.results_subdir)
        del m
        free()


def cmd_crop_analyze(env: Env, a):
    import pandas as pd

    from wmbench import crop_analysis

    out = env.run / "analysis_crop"
    res = crop_analysis.run(env.run, out, n_boot=a.boot)
    crop_analysis.plot(res, out)
    pd.set_option("display.width", 220)
    print(res["thresholds"].to_string(index=False))
    print(res["tolerances"].round(3).to_string())
    print(f"\nwrote tables and figures to {out}")


def detect_opts(env: Env, a) -> dict:
    """--results-subdir / --neg-limit / --neg-identity-only -> attack_detect keyword arguments."""
    return {"results_dir": env.run / a.results_subdir, "neg_limit": a.neg_limit,
            "neg_chains": {"identity"} if a.neg_identity_only else None}


def _prompts(env: Env, n: int) -> list[str]:
    from wmbench import data

    return [p["prompt"] for p in data.load_prompts(env.run / "data" / "prompts.jsonl")[:n]]


def cmd_calibrate(env: Env, a):
    import pandas as pd

    from wmbench import calibrate

    env.ensure_assets(need_videoseal=a.method == "guidance_vs")
    grid = [parse_set(a.set)] if a.set else GUIDANCE_GRID
    prompts = _prompts(env, a.n)
    pd.set_option("display.width", 200)
    for kw in grid:
        print(f"\n--- {a.method} {kw} ---")
        calibrate.calibrate(a.method, prompts, env.run, env.paths, env.kwargs(a.method), **kw)
        print(calibrate.calibration_table(env.run, a.method).to_string())


def cmd_repro(env: Env, a):
    from wmbench import calibrate

    env.ensure_assets(need_videoseal=True)
    kw = parse_set(a.set) or {"wm_scale": 500}
    print(calibrate.reproduce_guidance_claim(_prompts(env, a.n), env.run, env.paths, env.kwargs("guidance_vs"),
                                             **kw).to_string())


def cmd_paper_check(env: Env, a):
    from wmbench import paper_protocols as pp
    from wmbench.methods import build_method

    names = list(pp.PROTOCOLS) if a.methods == ["all"] else a.methods
    env.ensure_assets(need_videoseal=True)
    for name in names:
        print(f"\n=== {name}: {pp.PROTOCOLS[name]['source']}")
        m = build_method(name, env.paths, **env.kwargs(name))
        pp.run_protocol(m, env.run, limit=a.limit)
        del m
        free()
    cmd_paper_compare(env, a)


def cmd_paper_compare(env: Env, a):
    import pandas as pd

    from wmbench import paper_protocols as pp

    pd.set_option("display.width", 220)
    t = pp.compare(env.run)
    out = env.run / "analysis"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "paper_check.csv", index=False)
    print(t.drop(columns=["source"]).to_string(index=False))
    print(f"\nwrote {out / 'paper_check.csv'}")


def show_progress(env: Env, names: list[str] | None = None):
    from wmbench.utils import read_jsonl

    names = names or sorted({p.stem for p in (env.run / "meta").glob("*.jsonl")} |
                            {p.stem for p in (env.run / "results").glob("*.csv")})
    for n in names:
        meta = read_jsonl(env.run / "meta" / f"{n}.jsonl")
        res = env.run / "results" / f"{n}.csv"
        n_res = max(sum(1 for _ in open(res, encoding="utf-8")) - 1, 0) if res.exists() else 0
        print(f"{n:20s} images {len(meta):5d} | attack+detect rows {n_res:7d}")


def cmd_progress(env: Env, a):
    show_progress(env)


def cmd_analyze(env: Env, a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from wmbench import analysis

    out = env.run / "analysis"
    out.mkdir(exist_ok=True)
    df = analysis.load_results(env.run)
    methods = sorted(df.method.unique())
    summ = analysis.summary(df, fpr=a.fpr)
    summ.to_csv(out / "summary.csv", index=False)
    analysis.quality_table(env.run, methods).to_csv(out / "quality.csv")
    summ.pivot_table(index="attack", columns="method", values="bit_acc").round(4).to_csv(out / "bit_acc.csv")
    summ.pivot_table(index="attack", columns="method", values=f"tpr@{a.fpr:g}").round(4).to_csv(out / "tpr.csv")
    analysis.order_effects(summ).to_csv(out / "order_effects.csv", index=False)
    crop_defs = {k: analysis.crop_definitions(summ, k) for k in (0.75, 0.5, 0.25)}
    pd.concat(crop_defs, names=["keep"]).round(4).to_csv(out / "crop_definitions.csv")
    for fam, param in [("jpeg", "q"), ("resize", "scale"), ("crop", "keep"), ("crop_mask", "keep"), ("crop_resize", "keep"),
                       ("patch_insert", "area"), ("gaussian_noise", "sigma"), ("gaussian_blur", "sigma"),
                       ("rotate", "deg")]:
        curve = analysis.intensity_curve(summ, fam, param)
        if len(curve):
            ax = curve.plot(marker="o", title=f"{fam}: bit accuracy vs {param}", figsize=(6, 3.5))
            ax.figure.tight_layout()
            ax.figure.savefig(out / f"curve_{fam}.png", dpi=150)
            plt.close(ax.figure)
    for name in methods:
        attacks = [x for x in summ[summ.method == name].attack if x.count(">") <= 1]
        mat = analysis.per_bit_accuracy(df, name, attacks)
        if len(mat):
            ax = analysis.plot_per_bit(mat, title=name)
            ax.figure.tight_layout()
            ax.figure.savefig(out / f"perbit_{name}.png", dpi=150)
            plt.close(ax.figure)
    print(analysis.quality_table(env.run, methods).round(3).to_string())
    print(summ.pivot_table(index="attack", columns="method", values="bit_acc").round(3).to_string())
    print(f"\nwrote tables and figures to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("WMBENCH_ROOT", str(HERE.parent / "work")))
    ap.add_argument("--exp", default="exp1")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("data")
    p = sub.add_parser("posthoc")
    p.add_argument("methods", nargs="+", help=f"'all' or any of {POSTHOC_ALL}")
    p = [p]
    g = sub.add_parser("gen")
    g.add_argument("method", choices=["treering", "gaussian_shading", "guidance_vs"])
    g.add_argument("--skip-generate", action="store_true")
    g.add_argument("--skip-attack", action="store_true")
    for sp in (p[0], g):
        sp.add_argument("--limit", type=int, default=None)
        sp.add_argument("--preset", default=None, help="full | lite")
        sp.add_argument("--no-neg", action="store_true")
        sp.add_argument("--set", nargs="*", help="method kwargs, e.g. eta=100 reps=48")
        sp.add_argument("--results-subdir", default="results", help="e.g. results_crop for the crop study")
        sp.add_argument("--neg-limit", type=int, default=None, help="run negatives on the first N images only")
        sp.add_argument("--neg-identity-only", action="store_true", help="negatives only for the identity chain")
    c = sub.add_parser("calibrate")
    c.add_argument("method", choices=["guidance_vs"])
    c.add_argument("--n", type=int, default=16)
    c.add_argument("--set", nargs="*", help="one setting instead of the default grid")
    r = sub.add_parser("repro")
    r.add_argument("--n", type=int, default=8)
    r.add_argument("--set", nargs="*")
    pc = sub.add_parser("paper-check", help="re-run methods under their papers' protocols and compare")
    pc.add_argument("methods", nargs="+", help="'all' or method names with a protocol in paper_protocols.py")
    pc.add_argument("--limit", type=int, default=None)
    sub.add_parser("paper-compare", help="only rebuild the comparison table")
    npool = sub.add_parser("negpool", help="extra unwatermarked COCO images -> results_negpool (low-FPR thresholds)")
    npool.add_argument("methods", nargs="+")
    npool.add_argument("--n", type=int, default=4000)
    pp = sub.add_parser("preprocess", help="Exp D: input handling (resize/pad/autotrim/oracle) before the detector")
    pp.add_argument("methods", nargs="+", help=f"'all' or any of {EXP_D_METHODS}")
    pp.add_argument("--limit", type=int, default=None, help="images per class (default 150; DWT-DCT 60)")
    pp.add_argument("--results-subdir", default="results_preprocess")
    pb = sub.add_parser("probe", help="Exp I: GRN / spatial-logit probe of PixelSeal, VideoSeal, WAM")
    pb.add_argument("--limit", type=int, default=50)
    pr = sub.add_parser("preprocess-reg", help="Exp D add-on: register to the original (SIFT/ORB+RANSAC)")
    pr.add_argument("methods", nargs="+", help=f"'all' or any of {EXP_D_METHODS}")
    pr.add_argument("--kind", default="sift", choices=["sift", "orb"])
    pr.add_argument("--limit", type=int, default=None, help="images per class (default 150; DWT-DCT 60)")
    pr.add_argument("--results-subdir", default="results_preprocess_reg")
    ps = sub.add_parser("preprocess-sync", help="Exp D add-on: blind synchronization with SyncSeal")
    ps.add_argument("methods", nargs="+", help=f"'all' or any of {EXP_D_METHODS}")
    ps.add_argument("--limit", type=int, default=None, help="images per class (default 150; DWT-DCT 60)")
    ps.add_argument("--results-subdir", default="results_preprocess_sync")
    sh = sub.add_parser("shape", help="same-area 1:2 / 2:1 crops on existing watermarked images")
    sh.add_argument("methods", nargs="+", help=f"'all' or any of {EXP_D_METHODS}")
    sh.add_argument("--limit", type=int, default=None)
    sh.add_argument("--results-subdir", default="results_shape")
    ca = sub.add_parser("crop-analyze", help="crop study tables/figures -> analysis_crop/")
    ca.add_argument("--boot", type=int, default=500)
    sub.add_parser("progress")
    an = sub.add_parser("analyze")
    an.add_argument("--fpr", type=float, default=0.01)
    a = ap.parse_args(argv)

    env = Env(a.root, a.exp, a.config)
    {"data": cmd_data, "posthoc": cmd_posthoc, "gen": cmd_gen, "calibrate": cmd_calibrate, "repro": cmd_repro, "negpool": cmd_negpool, "crop-analyze": cmd_crop_analyze,
     "preprocess": cmd_preprocess, "probe": cmd_probe, "preprocess-reg": cmd_preprocess_reg, "preprocess-sync": cmd_preprocess_sync, "shape": cmd_shape,
     "progress": cmd_progress, "analyze": cmd_analyze, "paper-check": cmd_paper_check,
     "paper-compare": cmd_paper_compare}[a.cmd](env, a)


if __name__ == "__main__":
    main()
