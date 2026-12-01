"""Aggregate result CSVs: bit accuracy, TPR at fixed FPR, order effects, per-bit robustness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney statistic (ties count 1/2)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank(method="average").values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_results(run_root, methods: list[str] | None = None, subdir: str = "results") -> pd.DataFrame:
    files = sorted((Path(run_root) / subdir).glob("*.csv"))
    dfs = [pd.read_csv(f, dtype={"image_id": str, "bits_correct": str}, on_bad_lines="skip") for f in files
           if (methods is None or f.stem in methods) and f.stat().st_size > 0]
    if not dfs:
        raise FileNotFoundError("no result files")
    df = pd.concat(dfs, ignore_index=True)
    df["failed"] = df["error"].notna() & (df["error"].astype(str) != "")
    for c in ("bit_acc", "soft_corr", "score"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # a decoding failure counts as a chance-level message and the lowest possible score
    df.loc[df["failed"], "bit_acc"] = 0.5
    df.loc[df["failed"], "score"] = -np.inf
    return df


def load_meta(run_root, method: str) -> pd.DataFrame:
    return pd.read_json(Path(run_root) / "meta" / f"{method}.jsonl", lines=True, dtype={"id": str})


def quality_table(run_root, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        try:
            meta = load_meta(run_root, m)
        except (FileNotFoundError, ValueError):
            continue
        rows.append({"method": m, "n": len(meta), "psnr": meta["psnr"].replace(np.inf, np.nan).mean(),
                     "ssim": meta["ssim"].mean()})
    return pd.DataFrame(rows).set_index("method")


def threshold_at_fpr(neg_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold whose empirical FPR on negatives is <= fpr (score > thr => watermarked)."""
    s = np.sort(np.asarray(neg_scores, dtype=np.float64))
    s = s[np.isfinite(s)] if np.isfinite(s).any() else s
    if len(s) == 0:
        return np.inf
    k = int(np.ceil((1 - fpr) * len(s))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


def summary(df: pd.DataFrame, fpr: float = 0.01, threshold_from: str = "identity") -> pd.DataFrame:
    """Per (method, attack): mean bit accuracy on watermarked images and TPR at the given FPR.

    threshold_from="identity": threshold calibrated on unattacked negatives (deployment setting:
    the detector does not know which attack was applied). "same": calibrated on negatives that went
    through the same attack. Note: with N negatives, FPRs below 1/N are not measurable.
    """
    out = []
    for method, g in df.groupby("method"):
        neg_id = g[(g.is_wm == 0) & (g.attack == "identity")]["score"].values
        thr_id = threshold_at_fpr(neg_id, fpr) if len(neg_id) else np.nan
        for attack, ga in g.groupby("attack"):
            wm, neg = ga[ga.is_wm == 1], ga[ga.is_wm == 0]
            thr = thr_id if threshold_from == "identity" else threshold_at_fpr(neg["score"].values, fpr)
            out.append({
                "method": method, "attack": attack, "family": ga["family"].iloc[0], "n_ops": ga["n_ops"].iloc[0],
                "n": len(wm), "bit_acc": wm["bit_acc"].mean(),
                "msg_acc": (wm["bit_acc"] == 1.0).mean() if wm["bit_acc"].notna().any() else np.nan,
                f"tpr@{fpr:g}": (wm["score"] > thr).mean() if np.isfinite(thr) else np.nan,
                f"neg_pos_rate@{fpr:g}": (neg["score"] > thr).mean() if len(neg) and np.isfinite(thr) else np.nan,
                "fail_rate": wm["failed"].mean(),
            })
    return pd.DataFrame(out)


def intensity_curve(summ: pd.DataFrame, family: str, param: str, metric: str = "bit_acc") -> pd.DataFrame:
    """Pivot (param value x method) for one attack family, e.g. family='jpeg', param='q'."""
    s = summ[summ.family == family].copy()
    s[param] = s["attack"].str.extract(rf"{param}=([0-9.]+)")[0].astype(float)
    return s.pivot_table(index=param, columns="method", values=metric).sort_index()


def crop_definitions(summ: pd.DataFrame, keep: float = 0.5, metric: str = "bit_acc") -> pd.DataFrame:
    """Rows: method, columns: the three published 'crop' definitions at the same kept area."""
    names = {"crop": f"crop(keep={keep},position=random)", "crop_mask": f"crop_mask(keep={keep},position=random)",
             "crop_resize": f"crop_resize(keep={keep},position=random)"}
    s = summ[summ.attack.isin(names.values())]
    t = s.pivot_table(index="method", columns="attack", values=metric)
    return t.rename(columns={v: k for k, v in names.items()})[[k for k in names if names[k] in t.columns]]


def order_effects(summ: pd.DataFrame, metric: str = "bit_acc") -> pd.DataFrame:
    """For every pair of distortions A,B (as single steps of a composite chain), compare A>B with B>A."""
    comp = summ[summ.n_ops == 2].copy()
    parts = comp["attack"].str.split(">", expand=True)
    comp["first"], comp["second"] = parts[0], parts[1]
    rows = []
    for method, g in comp.groupby("method"):
        idx = {(a, b): v for a, b, v in zip(g["first"], g["second"], g[metric])}
        for (a, b), v in idx.items():
            if a < b and (b, a) in idx:
                rows.append({"method": method, "A": a, "B": b, f"A>B": v, f"B>A": idx[(b, a)],
                             "gap": v - idx[(b, a)]})
    return pd.DataFrame(rows).sort_values("gap", key=np.abs, ascending=False)


def per_bit_accuracy(df: pd.DataFrame, method: str, attacks: list[str] | None = None) -> pd.DataFrame:
    """Rows: attack, columns: bit index, values: fraction of watermarked images where that bit was correct."""
    g = df[(df.method == method) & (df.is_wm == 1) & df["bits_correct"].notna()]
    if attacks is not None:
        g = g[g.attack.isin(attacks)]
    rows = {}
    for attack, ga in g.groupby("attack"):
        mat = np.array([[c == "1" for c in s] for s in ga["bits_correct"]], dtype=float)
        rows[attack] = mat.mean(0)
    return pd.DataFrame(rows).T


def plot_per_bit(mat: pd.DataFrame, title: str = "", ax=None):
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(max(6, mat.shape[1] * 0.25), max(2, mat.shape[0] * 0.35)))[1]
    im = ax.imshow(mat.values, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_yticks(range(len(mat.index)), mat.index, fontsize=7)
    ax.set_xlabel("bit index")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.02)
    return ax
