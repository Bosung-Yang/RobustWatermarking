"""Crop study v2 analysis (CROP_STUDY_PLAN.md): per-factor curves, tolerances, realistic edits, CIs.

Thresholds are calibrated on identity negatives only (deployment setting: the detector does not know the
edit). Negatives are pooled from exp1 `results/` (covers or same-seed unwatermarked generations), the crop
study's own identity rows and, when present, the extra COCO pool in `results_negpool/`.
For in-generation methods the threshold is the stricter (max) of the generated-negative and the
real-photo threshold, i.e. FPR <= x on both populations.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import load_results, threshold_at_fpr

GENERATIVE = {"treering", "gaussian_shading", "guidance_vs"}


def _neg_df(run_root: Path, method: str, subdir: str) -> pd.DataFrame:
    f = run_root / subdir / f"{method}.csv"
    if not f.exists():
        return pd.DataFrame(columns=["image_id", "score"])
    d = pd.read_csv(f, usecols=["image_id", "is_wm", "attack", "score"], dtype={"image_id": str}, on_bad_lines="skip")
    d = d[(d.is_wm == 0) & (d.attack == "identity")].copy()
    d["score"] = pd.to_numeric(d["score"], errors="coerce")
    return d.dropna(subset=["score"]).drop_duplicates("image_id")


def thresholds(run_root, methods, fprs=(0.01, 0.001)) -> pd.DataFrame:
    run_root = Path(run_root)
    rows = []
    for m in methods:
        own_df = pd.concat([_neg_df(run_root, m, s) for s in ("results", "results_crop")], ignore_index=True)
        own = own_df.drop_duplicates("image_id")["score"].values
        pool = _neg_df(run_root, m, "results_negpool")["score"].values
        for f in fprs:
            if m in GENERATIVE:
                t = max(threshold_at_fpr(own, f) if len(own) else -np.inf,
                        threshold_at_fpr(pool, f) if len(pool) else -np.inf)
                n = len(own)
            else:
                allneg = np.concatenate([own, pool])
                t, n = threshold_at_fpr(allneg, f), len(allneg)
            rows.append({"method": m, "fpr": f, "thr": t, "n_neg": n, "n_pool": len(pool),
                         "measurable": max(n, len(pool)) * f >= 1})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, thr: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Per (method, attack): bit acc, TPR at each FPR, bootstrap 95% CI of TPR@1% (images resampled)."""
    rng = np.random.default_rng(seed)
    out = []
    wm = df[df.is_wm == 1]
    for (m, att), g in wm.groupby(["method", "attack"]):
        s = g["score"].values
        row = {"method": m, "attack": att, "family": g.family.iloc[0], "n": len(g), "bit_acc": g.bit_acc.mean(),
               "fail_rate": g.failed.mean()}
        for _, t in thr[thr.method == m].iterrows():
            row[f"tpr@{t.fpr:g}"] = (s > t.thr).mean() if t.measurable else np.nan
        t1 = thr[(thr.method == m) & (thr.fpr == 0.01)].thr
        if len(t1):
            bs = [(rng.choice(s, len(s)) > t1.iloc[0]).mean() for _ in range(n_boot)]
            row["tpr_lo"], row["tpr_hi"] = np.percentile(bs, [2.5, 97.5])
        out.append(row)
    s = pd.DataFrame(out)
    neg = df[df.is_wm == 0].merge(thr[thr.fpr == 0.01][["method", "thr"]], on="method")
    fp = neg.assign(pos=neg.score > neg.thr).groupby(["method", "attack"]).pos.mean().rename("neg_pos@0.01")
    return s.merge(fp, on=["method", "attack"], how="left")


def param(attack: str, key: str):
    m = re.search(rf"[(,]{key}=([^,)]+)", attack)
    if not m:
        return None
    v = m.group(1)
    try:
        return float(v)
    except ValueError:
        return v


def curve(s: pd.DataFrame, family: str, key: str, metric: str = "tpr@0.01", where: dict | None = None,
          zero: float | None = None) -> pd.DataFrame:
    """method x parameter table for single attacks of one family (optionally filtered by other params).
    `zero` adds the identity row at that parameter value (e.g. shift 0, zoom 1)."""
    t = s[(s.family == family) & ~s.attack.str.contains(">")].copy()
    for k, v in (where or {}).items():
        t = t[t.attack.map(lambda a: param(a, k)) == v]
    t[key] = t.attack.map(lambda a: param(a, key))
    if where is None or "mode" not in where:
        if family == "shift":
            t = t[~t.attack.str.contains("mode=")]
        if family == "crop_mask":
            pass
    p = t.pivot_table(index=key, columns="method", values=metric)
    if zero is not None:
        ident = s[s.attack == "identity"].set_index("method")[metric]
        p.loc[zero] = ident.reindex(p.columns)
    return p.sort_index()


def tolerance(p: pd.DataFrame, level: float = 0.5, decreasing_with: str = "up", min_points: int = 1) -> pd.Series:
    """First parameter value (linear interpolation over finite points) at which TPR hits/falls below `level`.
    decreasing_with="up": strength grows with the parameter (shift px, zoom); "down": with smaller values
    (kept area). Returns +inf (for 'up') or 0.0 (for 'down') when TPR stays above `level` across all points,
    and NaN when fewer than `min_points` finite curve points are present (e.g. single-point lite suites)."""
    out = {}
    idx = p.index.values.astype(float)
    order = np.argsort(idx) if decreasing_with == "up" else np.argsort(-idx)
    for m in p.columns:
        y_all, x_all = p[m].values[order], idx[order]
        finite = np.isfinite(y_all)
        y, x = y_all[finite], x_all[finite]
        if len(y) < min_points:
            out[m] = np.nan
            continue
        val = np.inf if decreasing_with == "up" else 0.0
        for i in range(len(y)):
            if y[i] < level or np.isclose(y[i], level):
                if i == 0:
                    val = x[i]
                elif y[i - 1] > level:
                    val = x[i - 1] + (y[i - 1] - level) / (y[i - 1] - y[i]) * (x[i] - x[i - 1])
                else:
                    val = x[i]
                break
        out[m] = float(val)
    return pd.Series(out)


DETECTOR_INPUT_SIZE = {
    "cin": 128,
    "dwtdct": 512,
    "gaussian_shading": 512,
    "guidance_vs": 256,
    "hidden": 256,
    "mbrs": 256,
    "pixelseal": 256,
    "treering": 512,
    "trustmark": 256,
    "videoseal": 256,
    "wam": 256,
}


def add_normalized_tolerances(tol: pd.DataFrame, canvas_width: int = 512) -> pd.DataFrame:
    """Append image-width percentage and detector-grid pixel shift tolerances."""
    out = tol.copy()
    out["T50_pct_W"] = (out["T50_px"] / float(canvas_width)) * 100.0
    out["R_d"] = pd.Series(DETECTOR_INPUT_SIZE).reindex(out.index)
    out["T50_det_px"] = out["T50_px"] * (out["R_d"] / float(canvas_width))
    return out


def rank_correlations(
    s: pd.DataFrame, metric: str = "tpr@0.01", exclude_methods: tuple[str, ...] | list[str] = ()
) -> pd.DataFrame:
    """Compute Kendall rank correlation (tau-b) across alignment-preserving mask vs geometric edits."""
    from scipy.stats import kendalltau

    excl = set(exclude_methods)
    full_methods = sorted([m for m, g in s.groupby("method") if len(g) >= 100 and m not in excl])
    sub = s[s.method.isin(full_methods)]

    single_pts = {
        "mask_0.5": "crop_mask(keep=0.5,position=random)",
        "crop_0.5_random": "crop(keep=0.5,position=random)",
        "crop_0.5_center": "crop(keep=0.5,position=center)",
        "pad_0.1_white": "pad(fill=255,frac=0.1)",
        "shift_8px": "shift(dx=8)",
    }
    pt_df = pd.DataFrame({
        k: sub[sub.attack == att].set_index("method")[metric]
        for k, att in single_pts.items()
    }).loc[full_methods]

    fam_df = sub.groupby(["method", "family"])[metric].mean().unstack("family").loc[full_methods]

    rows: list[dict] = []
    pt_keys = list(single_pts.keys())
    for i in range(len(pt_keys)):
        for j in range(i + 1, len(pt_keys)):
            a, b = pt_keys[i], pt_keys[j]
            tau, pval = kendalltau(pt_df[a], pt_df[b])
            rows.append({"scope": "single_point", "cond_a": a, "cond_b": b, "n_methods": len(full_methods),
                         "kendall_tau": float(tau), "p_value": float(pval)})
    fam_pairs = [
        ("crop_mask", "crop"), ("crop_mask", "aspect_crop"), ("crop_mask", "pad"), ("crop_mask", "shift"),
        ("crop", "zoom"), ("crop", "aspect_crop"), ("crop", "pad"), ("crop", "shift"),
    ]
    for a, b in fam_pairs:
        tau, pval = kendalltau(fam_df[a], fam_df[b])
        rows.append({"scope": "family_mean", "cond_a": a, "cond_b": b, "n_methods": len(full_methods),
                     "kendall_tau": float(tau), "p_value": float(pval)})
    return pd.DataFrame(rows)


def rank_correlation_robustness(
    s: pd.DataFrame,
    metric: str = "tpr@0.01",
    exclude_methods: tuple[str, ...] | list[str] = (),
    n_boot: int = 4000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute 95% method-bootstrap CIs and leave-one-out min/max tau-b over full-suite pipelines."""
    from scipy.stats import kendalltau

    excl = set(exclude_methods)
    full_methods = sorted([m for m, g in s.groupby("method") if len(g) >= 100 and m not in excl])
    sub = s[s.method.isin(full_methods)]
    fam_df = sub.groupby(["method", "family"])[metric].mean().unstack("family").loc[full_methods]
    fam_pairs = [
        ("crop_mask", "crop"), ("crop_mask", "aspect_crop"), ("crop_mask", "pad"), ("crop_mask", "shift"),
        ("crop", "zoom"), ("crop", "aspect_crop"), ("crop", "pad"), ("crop", "shift"),
    ]
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(full_methods), size=(n_boot, len(full_methods)))
    rows = []
    for a, b in fam_pairs:
        va, vb = fam_df[a].values, fam_df[b].values
        tau_full, p_full = kendalltau(va, vb)
        loos = [(m, float(kendalltau(fam_df.drop(index=m)[a], fam_df.drop(index=m)[b])[0])) for m in full_methods]
        loo_min = min(loos, key=lambda x: x[1])
        loo_max = max(loos, key=lambda x: x[1])
        b_vals = [float(kendalltau(va[idx], vb[idx])[0]) for idx in boot_idx]
        b_vals = [v for v in b_vals if np.isfinite(v)]
        ci_lo, ci_hi = np.percentile(b_vals, [2.5, 97.5]) if b_vals else (np.nan, np.nan)
        rows.append({
            "cond_a": a, "cond_b": b, "n_methods": len(full_methods),
            "kendall_tau": float(tau_full), "p_value": float(p_full),
            "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
            "loo_min": loo_min[1], "loo_min_drop": loo_min[0],
            "loo_max": loo_max[1], "loo_max_drop": loo_max[0],
        })
    return pd.DataFrame(rows)


def run(run_root, out_dir=None, n_boot: int = 500) -> dict:
    run_root = Path(run_root)
    out = Path(out_dir or run_root / "analysis_crop")
    out.mkdir(exist_ok=True)
    df = load_results(run_root, subdir="results_crop")
    methods = sorted(df.method.unique())
    thr = thresholds(run_root, methods)
    thr.to_csv(out / "thresholds.csv", index=False)
    s = summarize(df, thr, n_boot=n_boot)
    s.to_csv(out / "summary.csv", index=False)
    T = "tpr@0.01"
    tabs = {
        "shift": curve(s, "shift", "dx", zero=0.0),
        "zoom": curve(s, "zoom", "z", zero=1.0),
        "crop_center": curve(s, "crop", "keep", where={"position": "center"}),
        "crop_random": curve(s, "crop", "keep", where={"position": "random"}),
        "trim_left": curve(s, "trim", "px", where={"side": "left"}),
    }
    for f in ("255", "0", "blur", "donor"):
        tabs[f"pad_{f}"] = curve(s, "pad", "frac", where={"fill": float(f) if f.isdigit() else f})
    # occlusion x fill at fixed kept area
    m = s[(s.family == "crop_mask") & ~s.attack.str.contains(">")].copy()
    m["keep"] = m.attack.map(lambda a: param(a, "keep"))
    m["fill"] = m.attack.map(lambda a: param(a, "fill")).fillna("black(0)").astype(str)
    for k in (0.75, 0.5, 0.25):
        tabs[f"mask_fill_keep{k}"] = m[m.keep == k].pivot_table(index="fill", columns="method", values=T)
    tabs["mask_black"] = m[m.fill == "black(0)"].pivot_table(index="keep", columns="method", values=T).sort_index()
    for name, t in tabs.items():
        t.round(3).to_csv(out / f"curve_{name}.csv")
    tol = add_normalized_tolerances(pd.DataFrame({
        "T50_px": tolerance(tabs["shift"], decreasing_with="up", min_points=2),
        "Z50": tolerance(tabs["zoom"], decreasing_with="up", min_points=2),
        "K50_center_area": tolerance(tabs["crop_center"], decreasing_with="down", min_points=2),
        "K50_random_area": tolerance(tabs["crop_random"], decreasing_with="down", min_points=2),
        "P50_white_border": tolerance(tabs["pad_255"], decreasing_with="up", min_points=2),
        "C50_black_mask_area": tolerance(tabs["mask_black"], decreasing_with="down", min_points=2),
    }))
    tol.round(3).to_csv(out / "tolerances.csv")
    rc = rank_correlations(s)
    rc.round(4).to_csv(out / "rank_correlations.csv", index=False)
    real = s[s.family.isin(["aspect_crop", "story", "screenshot", "collage", "patch_insert", "paste_into_host",
                            "crop_pad"]) | s.attack.str.contains(">") | s.attack.str.startswith("trim(px=2,side=all")
             | s.attack.str.startswith("trim(px=5")]
    real.pivot_table(index="attack", columns="method", values=T).round(3).to_csv(out / "realistic.csv")
    return {"summary": s, "thresholds": thr, "tables": tabs, "tolerances": tol, "rank_correlations": rc}


def plot(res: dict, out_dir) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    specs = [("shift", "shift (px, diagonal)", True), ("zoom", "center zoom factor", True),
             ("crop_random", "real crop, kept area (random position)", False),
             ("pad_255", "white border (fraction of side)", True), ("mask_black", "black mask, kept area", False),
             ("trim_left", "trim left edge (px)", True)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, title, logx) in zip(axes.ravel(), specs):
        t = res["tables"].get(k)
        if t is None or t.empty:
            continue
        for mth in t.columns:
            ax.plot(t.index, t[mth], marker="o", ms=3, label=mth)
        if logx and k in ("shift", "trim_left"):
            ax.set_xscale("symlog", linthresh=1)
        if not logx:
            ax.invert_xaxis()
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("TPR @ 1% FPR")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "factor_curves.png", dpi=150)
    plt.close(fig)
