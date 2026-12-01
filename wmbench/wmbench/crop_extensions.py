"""Extended analysis routines for Crop Study v2:
  - Experiment B: Composite factor prediction (translation x zoom, mask x shift, op x JPEG)
  - Experiment F: Binomial p-value calibration vs empirical FPR & attacked-negative FPR
  - Experiment D summary: Detector preprocessing comparison with matched FPR control
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from .analysis import load_results
from .crop_analysis import thresholds


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"image_id": str, "bits_correct": str}, on_bad_lines="skip")
    for c in ("bit_acc", "soft_corr", "score"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _load_all_crop(root: Path) -> dict[str, pd.DataFrame]:
    df = load_results(root, subdir="results_crop")
    return {m: g for m, g in df.groupby("method")}


def _tpr(scores: np.ndarray, thr: float) -> float:
    return float((scores > thr).mean()) if len(scores) else np.nan

DEFAULT_NBITS = {
    "videoseal": 256,
    "pixelseal": 256,
    "mbrs": 256,
    "trustmark": 100,
    "hidden": 48,
    "wam": 32,
    "cin": 30,
    "dwtdct": 48,
    "gaussian_shading": 256,
    "guidance_vs": 256,
}


def _infer_nbits(df: pd.DataFrame, method: str) -> int | None:
    if "bits_correct" in df.columns:
        s = df["bits_correct"].dropna().astype(str)
        s = s[s.str.len() > 0]
        if len(s):
            return int(s.iloc[0].__len__())
    return DEFAULT_NBITS.get(method)


def _expected_shift_tpr(shift_x: np.ndarray, shift_tpr: np.ndarray, keep: float,
                        size: int = 512, anchor: str = "center") -> float:
    """Exact expectation E[TPR_shift(L_inf)] over discrete uniform crop-box placements.
    Note: clamps via np.interp when box span exceeds max(shift_x); valid only if shift curve covers span."""
    s = max(1, round(size * np.sqrt(keep)))
    span = size - s
    if span <= 0:
        return float(shift_tpr[0])
    coords = np.arange(span + 1, dtype=float)
    target = 0.0 if anchor == "topleft" else span / 2.0
    d1d = np.abs(coords - target)
    # Full 2D outer grid max(|dx|, |dy|) over all (span+1)^2 placements.
    d2d = np.maximum(d1d[:, None], d1d[None, :]).ravel()
    return float(np.interp(d2d, shift_x, shift_tpr).mean())


def _mask_tpr_table(wm: pd.DataFrame, thr: float) -> dict[tuple[float, str], float]:
    out: dict[tuple[float, str], float] = {}
    sub = wm[wm.family == "crop_mask"]
    for att, g in sub.groupby("attack"):
        # Parse e.g. crop_mask(fill=donor,keep=0.5,position=random) or crop_mask(keep=0.5,position=random)
        inner = att[att.find("(") + 1:att.rfind(")")]
        kv = dict(p.split("=", 1) for p in inner.split(",") if "=" in p)
        if kv.get("position", "random") != "random":
            continue
        k = float(kv["keep"])
        fill = kv.get("fill", "0")
        out[(k, fill)] = _tpr(g.score.to_numpy(), thr)
    return out


def predict_composite(run_root, fpr: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment B: test multiplicative & minimum single-factor predictors against actual composites.

    Evaluates:
      1) crop(keep=k, random)  ~ crop(keep=k, center) [zoom] * E[shift(d_eff)]
      2) crop_pad(keep, anchor, fill) ~ crop_mask(keep, fill) * E[shift(d_eff)]
      3) pad(frac, fill) ~ crop_mask(keep_eq=1/(1+2*frac)^2, fill) and paste_into_host(area_eq)
      4) <base> > jpeg(q=80)  ~ base * jpeg(q=80)
    Returns (detailed_df, mae_summary_df).
    """
    root = Path(run_root)
    crops = _load_all_crop(root)
    thrs = thresholds(root, crops, fprs=(fpr,))
    thr_map = dict(zip(thrs.method, thrs.thr))

    rows: list[dict] = []
    for m, df in sorted(crops.items()):
        thr = thr_map.get(m)
        if thr is None or not np.isfinite(thr):
            continue
        wm = df[df.is_wm == 1]
        att_tpr = {att: _tpr(g.score.to_numpy(), thr) for att, g in wm.groupby("attack")}
        id_tpr = att_tpr.get("identity", np.nan)

        # Build shift curve anchored at (0, identity), excluding circular roll variants
        shift_pts = [(0.0, id_tpr)]
        for att, val in att_tpr.items():
            if att.startswith("shift(dx=") and "mode=" not in att:
                dx = float(att.split("dx=")[1].rstrip(")"))
                shift_pts.append((dx, val))
        shift_pts.sort()
        sx = np.array([p[0] for p in shift_pts])
        st = np.array([p[1] for p in shift_pts])

        # 1) crop(keep, random) vs crop(keep, center) * E[shift]
        for k in (0.99, 0.98, 0.95, 0.9, 0.81, 0.75, 0.6, 0.5, 0.36, 0.25, 0.1):
            obs = att_tpr.get(f"crop(keep={k},position=random)")
            zoom_tpr = att_tpr.get(f"crop(keep={k},position=center)")
            if obs is None or zoom_tpr is None:
                continue
            shift_tpr = _expected_shift_tpr(sx, st, k, anchor="center")
            rows.append({
                "method": m, "group": "crop_random", "attack": f"crop(keep={k},position=random)",
                "observed_tpr": obs, "factor_a": zoom_tpr, "factor_b": shift_tpr,
                "pred_mult": zoom_tpr * shift_tpr, "pred_min": min(zoom_tpr, shift_tpr),
                "err_mult": obs - zoom_tpr * shift_tpr,
            })

        # 2) crop_pad vs crop_mask * E[shift]
        mask_map = _mask_tpr_table(wm, thr)
        for att, obs in att_tpr.items():
            if not att.startswith("crop_pad("):
                continue
            inner = att[att.find("(") + 1:att.rfind(")")]
            kv = dict(p.split("=", 1) for p in inner.split(",") if "=" in p)
            k = float(kv["keep"])
            anchor = kv["anchor"]
            fill = kv["fill"]
            mtpr = mask_map.get((k, fill))
            if mtpr is None:
                continue
            stpr = _expected_shift_tpr(sx, st, k, anchor=anchor)
            rows.append({
                "method": m, "group": "crop_pad", "attack": att,
                "observed_tpr": obs, "factor_a": mtpr, "factor_b": stpr,
                "pred_mult": mtpr * stpr, "pred_min": min(mtpr, stpr),
                "err_mult": obs - mtpr * stpr,
            })

        # 3) pad(frac, fill) vs crop_mask at matched kept area (where available)
        for att, obs in att_tpr.items():
            if not att.startswith("pad("):
                continue
            inner = att[att.find("(") + 1:att.rfind(")")]
            kv = dict(p.split("=", 1) for p in inner.split(",") if "=" in p)
            frac = float(kv["frac"])
            fill = kv["fill"]
            k_eq = 1.0 / (1.0 + 2.0 * frac) ** 2
            avail = sorted([(k, v) for (k, fl), v in mask_map.items() if fl == fill])
            if len(avail) >= 2:
                pred_mask = float(np.interp(k_eq, [a[0] for a in avail], [a[1] for a in avail]))
                rows.append({
                    "method": m, "group": "pad_vs_mask", "attack": att,
                    "observed_tpr": obs, "factor_a": pred_mask, "factor_b": k_eq,
                    "pred_mult": pred_mask, "pred_min": pred_mask,
                    "err_mult": obs - pred_mask,
                })

        # 4) <base> > jpeg(q=80) using exp1 results/<m>.csv for standalone jpeg(q=80)
        res_path = root / "results" / f"{m}.csv"
        if res_path.exists():
            r_df = _read_csv(res_path)
            r_wm = r_df[(r_df.is_wm == 1) & (r_df.attack == "jpeg(q=80)")]
            if len(r_wm):
                jpeg_tpr = _tpr(r_wm.score.dropna().to_numpy(), thr)
                for att, obs in att_tpr.items():
                    if att.endswith(">jpeg(q=80)") and att.count(">") == 1:
                        base = att[: -len(">jpeg(q=80)")]
                        btpr = att_tpr.get(base)
                        if btpr is not None:
                            rows.append({
                                "method": m, "group": "op_plus_jpeg80", "attack": att,
                                "observed_tpr": obs, "factor_a": btpr, "factor_b": jpeg_tpr,
                                "pred_mult": btpr * jpeg_tpr, "pred_min": min(btpr, jpeg_tpr),
                                "err_mult": obs - btpr * jpeg_tpr,
                            })

    pred_df = pd.DataFrame(rows)
    if not len(pred_df):
        return pred_df, pd.DataFrame()
    pred_df["abs_err_mult"] = pred_df["err_mult"].abs()
    pred_df["abs_err_min"] = (pred_df["observed_tpr"] - pred_df["pred_min"]).abs()
    mae_df = (pred_df.groupby(["method", "group"])
              .agg(n=("attack", "count"),
                   mae_mult=("abs_err_mult", "mean"),
                   mae_min=("abs_err_min", "mean"),
                   bias_mult=("err_mult", "mean"),
                   max_abs_err=("abs_err_mult", "max"))
              .reset_index())
    return pred_df, mae_df


def pvalue_calibration(run_root, alphas=(0.05, 0.01, 0.001, 1e-4)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment F: compare theoretical Binomial(n, 0.5) p-value cutoffs to empirical FPR.

    Returns (clean_calibration_df, attacked_negative_fpr_df).
    """
    root = Path(run_root)
    crops = _load_all_crop(root)
    cal_rows: list[dict] = []
    att_rows: list[dict] = []

    for m, df in sorted(crops.items()):
        nbits = _infer_nbits(df, m)
        if not nbits:
            continue

        # Gather all clean negatives (identity + negpool) without double-counting overlapping IDs.
        neg_parts = []
        sub_c = df[(df.is_wm == 0) & (df.attack == "identity")][["image_id", "bit_acc"]].copy()
        sub_c["_src"] = "crop"
        neg_parts.append(sub_c)
        for src_name, sub_dir in (("exp1", "results"), ("negpool", "results_negpool")):
            p = root / sub_dir / f"{m}.csv"
            if p.exists():
                ndf = _read_csv(p)
                ndf = ndf[(ndf.is_wm == 0) & (ndf.attack == "identity")][["image_id", "bit_acc"]].copy()
                ndf["_src"] = src_name
                neg_parts.append(ndf)
        negs = pd.concat(neg_parts, ignore_index=True).dropna(subset=["bit_acc"])
        # Keep unique COCO cover IDs across exp1/crop, plus all disjoint negpool images.
        negs["image_id"] = negs["image_id"].astype(str)
        negs = negs.drop_duplicates(subset=["image_id"], keep="first")
        if not len(negs):
            continue

        bacc = negs.bit_acc.to_numpy(dtype=float)
        k_hits = np.round(bacc * nbits).astype(int)
        # Upper-tail exact p-value P(Bin(nbits, 0.5) >= k_hits).
        pvals = binom.sf(k_hits - 1, nbits, 0.5)
        theo_std = 0.5 / np.sqrt(nbits)
        emp_mean = float(bacc.mean())
        emp_std = float(bacc.std())

        for a in alphas:
            emp_fpr = float((pvals <= a).mean())
            cal_rows.append({
                "method": m, "nbits": nbits, "n_neg": len(negs),
                "nominal_alpha": float(a), "empirical_fpr": emp_fpr,
                "inflation_ratio": (emp_fpr / a) if a > 0 else np.nan,
                "neg_mean_bit_acc": emp_mean, "neg_std_bit_acc": emp_std,
                "binom_std_bit_acc": theo_std, "std_ratio": emp_std / theo_std,
            })

        # Attacked negative FPR inflation using 1% empirical identity score threshold.
        thrs = thresholds(root, [m], fprs=(0.01,))
        if len(thrs) and np.isfinite(thrs.thr.iloc[0]):
            thr = float(thrs.thr.iloc[0])
            neg_att = df[df.is_wm == 0]
            for att, g in neg_att.groupby("attack"):
                scores = g.score.dropna().to_numpy(dtype=float)
                if len(scores) >= 20:
                    att_rows.append({
                        "method": m, "attack": att, "n_neg": len(scores),
                        "neg_fpr@0.01_thr": _tpr(scores, thr),
                    })

    return pd.DataFrame(cal_rows), pd.DataFrame(att_rows)


def summarize_preprocess(run_root, out_subdir: str = "results_preprocess",
                         fpr: float = 0.01) -> pd.DataFrame:
    """Summarize Experiment D: compute policy-calibrated TPR and clean/attacked FPR shifts."""
    root = Path(run_root)
    pdir = root / out_subdir
    if not pdir.exists():
        return pd.DataFrame()
    rows: list[dict] = []
    for csv_path in sorted(pdir.glob("*.csv")):
        m = csv_path.stem
        df = _read_csv(csv_path)
        if not len(df):
            continue
        # Use baseline resize identity negatives as common unmitigated threshold reference,
        # AND each policy's own identity negatives as policy-calibrated threshold.
        ref_neg = df[(df.policy == "resize") & (df.is_wm == 0) & (df.attack == "identity")].score.dropna().to_numpy()
        ref_thr = float(np.quantile(ref_neg, 1.0 - fpr)) if len(ref_neg) else np.nan
        for pol, gp in df.groupby("policy"):
            pneg = gp[(gp.is_wm == 0) & (gp.attack == "identity")].score.dropna().to_numpy()
            p_thr = float(np.quantile(pneg, 1.0 - fpr)) if len(pneg) else np.nan
            for att, ga in gp.groupby("attack"):
                wm_s = ga[ga.is_wm == 1].score.dropna().to_numpy()
                ng_s = ga[ga.is_wm == 0].score.dropna().to_numpy()
                if not len(wm_s):
                    continue
                rows.append({
                    "method": m, "policy": pol, "attack": att,
                    "n_wm": len(wm_s), "n_neg": len(ng_s),
                    "bit_acc": float(ga[ga.is_wm == 1].bit_acc.mean()) if "bit_acc" in ga else np.nan,
                    "tpr_policy_thr": _tpr(wm_s, p_thr) if np.isfinite(p_thr) else np.nan,
                    "tpr_resize_thr": _tpr(wm_s, ref_thr) if np.isfinite(ref_thr) else np.nan,
                    "neg_fpr_at_resize_thr": _tpr(ng_s, ref_thr) if (len(ng_s) and np.isfinite(ref_thr)) else np.nan,
                    "neg_fpr_at_policy_thr": _tpr(ng_s, p_thr) if (len(ng_s) and np.isfinite(p_thr)) else np.nan,
                })
    return pd.DataFrame(rows)
