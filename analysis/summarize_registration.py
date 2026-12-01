"""Summarize the Exp D registration add-on (policy `register_sift`) the same way as
exp_d_preprocess/preprocess_calibrated_summary.csv: TPR at the pooled clean-negative thresholds
(joint_benchmark/thresholds.csv, 3,872 COCO negatives), plus registration error statistics.

    python analysis/summarize_registration.py [--check]

--check first recomputes the existing calibrated summary from raw/*.csv to confirm the conventions.
Reads  <runs>/exp1/results_preprocess_reg/<method>{,_reglog}.csv from a benchmark run, or the released copies in
       data/exp_d_preprocess/raw_reg/ when there is no run
Writes outputs/exp_d_preprocess/ (raw_reg/, registration_calibrated_summary.csv, registration_error_summary.csv)
"""

from __future__ import annotations

import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paths import DATA, OUT as OUT_ROOT, RUNS  # noqa: E402

EXP_D = DATA / "exp_d_preprocess"  # released data (read only)
OUT = OUT_ROOT / "exp_d_preprocess"  # this script's outputs
THR = pd.read_csv(DATA / "joint_benchmark" / "thresholds.csv")
RUN = RUNS / "exp1" / "results_preprocess_reg"
if not RUN.exists():  # no benchmark run: use the released per-image results
    RUN = EXP_D / "raw_reg"
METHODS = ["cin", "mbrs", "dwtdct", "hidden", "trustmark", "wam", "videoseal", "pixelseal"]


def calibrate(raw: pd.DataFrame, method: str) -> pd.DataFrame:
    # score >= threshold counts as detected, as in preprocess_calibrated_summary.csv (`--check` reproduces it
    # exactly); ties only occur for DWT-DCT, whose scores are multiples of 1/48.
    t = THR[THR["method"] == method].set_index("fpr")["thr"]
    rows = []
    for (pol, att), g in raw.groupby(["policy", "attack"]):
        wm, neg = g[g["is_wm"] == 1], g[g["is_wm"] == 0]
        sw, sn = wm["score"].astype(float), neg["score"].astype(float)
        rows.append({"method": method, "policy": pol, "attack": att, "family": g["family"].iloc[0],
                     "n_wm": len(wm), "n_neg": len(neg), "bit_acc": wm["bit_acc"].astype(float).mean(),
                     "tpr_at_0.01_pool": float((sw >= t[0.01]).mean()),
                     "tpr_at_0.001_pool": float((sw >= t[0.001]).mean()),
                     "neg_fpr_at_0.01_pool": float((sn >= t[0.01]).mean()),
                     "neg_fpr_at_0.001_pool": float((sn >= t[0.001]).mean()),
                     "mean_ms": wm["ms"].astype(float).mean()})
    return pd.DataFrame(rows)


def check() -> None:
    ref = pd.read_csv(EXP_D / "preprocess_calibrated_summary.csv")
    worst = 0.0
    for m in METHODS:
        got = calibrate(pd.read_csv(EXP_D / "raw" / f"{m}.csv"), m)
        mg = got.merge(ref, on=["method", "policy", "attack"], suffixes=("", "_ref"))
        for c in ("tpr_at_0.01_pool", "tpr_at_0.001_pool", "neg_fpr_at_0.01_pool", "neg_fpr_at_0.001_pool"):
            worst = max(worst, float((mg[c] - mg[c + "_ref"]).abs().max()))
        assert len(mg) == len(ref[ref["method"] == m]), m
    print(f"check: max |diff| vs preprocess_calibrated_summary.csv = {worst:.6f}")
    assert worst < 1e-5


def main() -> None:
    if "--check" in sys.argv:
        check()
    out_raw = OUT / "raw_reg"
    out_raw.mkdir(parents=True, exist_ok=True)
    summ, logs = [], []
    for m in METHODS:
        src, lsrc = RUN / f"{m}.csv", RUN / f"{m}_reglog.csv"
        if not src.exists():
            print(f"missing {src}")
            continue
        shutil.copy2(src, out_raw / src.name)
        shutil.copy2(lsrc, out_raw / lsrc.name)
        summ.append(calibrate(pd.read_csv(src), m))
        logs.append(pd.read_csv(lsrc))
    s = pd.concat(summ, ignore_index=True)
    s.to_csv(OUT / "registration_calibrated_summary.csv", index=False)
    lg = pd.concat(logs, ignore_index=True)
    ok = lg[lg["ok"] == 1]
    e = lg.groupby("attack").agg(n=("ok", "size"), ok_rate=("ok", "mean"), inliers_median=("n_inl", "median"))
    e = e.join(ok.groupby("attack").agg(err_mean_median=("err_mean", "median"), err_mean_p95=("err_mean", lambda x: np.percentile(x, 95)),
                                         err_max_max=("err_max", "max"), scale_err_absmax=("scale_err", lambda x: x.abs().max()),
                                         rot_absmax_deg=("rot_deg", lambda x: x.abs().max()), reg_ms_median=("reg_ms", "median")))
    e.to_csv(OUT / "registration_error_summary.csv")
    pd.set_option("display.width", 250)
    print(e.round(4).to_string())
    print(f"\nall queries: n={len(lg)}, ok={lg['ok'].mean():.4f}, err_mean median={ok['err_mean'].median():.4f}, "
          f"p95={np.percentile(ok['err_mean'], 95):.4f}, err_max max={ok['err_max'].max():.4f}, "
          f"|scale err| max={ok['scale_err'].abs().max():.2e}")
    print(f"wrote {len(s)} summary rows for {s['method'].nunique()} methods")


if __name__ == "__main__":
    main()
