"""Summarize the SyncSeal add-on to the input-handling experiment (Exp D) the same way as the other policies.

    python analysis/summarize_sync.py

Each of the 150 watermarked images per post-hoc method (60 for DWT-DCT) also carries the SyncSeal synchronization
watermark [fernandez2025syncseal]; negatives are clean covers without either watermark. Policies:
  sync_none    attacked image as is (cost of the extra watermark only)
  sync_unwarp  the released `unwarp` with SyncSeal's predicted corners (blind: no original, no crop position)
  sync_fine    same prediction, one bilinear perspective warp without the 256-grid rounding of `unwarp`
  sync_oracle  true position (oracle_realign), i.e. the upper bound with the extra watermark present
TPR uses the pooled clean-negative thresholds (joint_benchmark/thresholds.csv, `score >= thr`), as in
preprocess_calibrated_summary.csv and registration_calibrated_summary.csv.

Reads  <runs>/exp1/results_preprocess_sync/<method>{,_synclog,_quality}.csv from a benchmark run, or the released
       copies in data/exp_d_preprocess/raw_sync/ when there is no run
Writes outputs/exp_d_preprocess/ (raw_sync/, sync_calibrated_summary.csv, sync_regions.csv, sync_error_summary.csv,
       sync_quality.csv)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RUNS  # noqa: E402
from summarize_registration import EXP_D, METHODS, OUT, calibrate  # noqa: E402

RUN = RUNS / "exp1" / "results_preprocess_sync"
if not RUN.exists():  # no benchmark run: use the released per-image results
    RUN = EXP_D / "raw_sync"
SOLID7 = ["pad(fill=0,frac=0.2)", "pad(fill=255,frac=0.05)", "pad(fill=255,frac=0.2)", "story(fill=0)",
          "story(fill=255)", "story(fill=255)>jpeg(q=80)", "screenshot(scale=0.8)"]
PARTIAL5 = ["crop_pad(anchor=center,fill=0,keep=0.5,position=random)",
            "crop_pad(anchor=center,fill=255,keep=0.5,position=random)",
            "crop_pad(anchor=topleft,fill=0,keep=0.5,position=random)", "shift(dx=16)", "shift(dx=4)"]
PURE6 = ["aspect_crop(ratio=0.5625)", "aspect_crop(ratio=0.8)", "crop(keep=0.5,position=center)",
         "crop(keep=0.5,position=random)", "crop(keep=0.75,position=random)", "crop(keep=0.9,position=random)"]
BLUR2 = ["pad(fill=blur,frac=0.2)", "story(fill=blur)"]
POLICIES = ["resize", "pad_center", "autotrim", "sync_none", "sync_unwarp", "sync_fine", "sync_oracle",
            "oracle_realign", "register_sift"]
TP, NF = "tpr_at_0.001_pool", "neg_fpr_at_0.001_pool"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "raw_sync").mkdir(exist_ok=True)
summ, logs, qual = [], [], []
for m in METHODS:
    for suffix in ("", "_synclog", "_quality"):
        shutil.copy2(RUN / f"{m}{suffix}.csv", OUT / "raw_sync" / f"{m}{suffix}.csv")
    summ.append(calibrate(pd.read_csv(RUN / f"{m}.csv", dtype={"image_id": str}), m))
    logs.append(pd.read_csv(RUN / f"{m}_synclog.csv", dtype={"image_id": str}))
    qual.append(pd.read_csv(RUN / f"{m}_quality.csv", dtype={"image_id": str}))
s = pd.concat(summ, ignore_index=True)
s.to_csv(OUT / "sync_calibrated_summary.csv", index=False)
attacks = sorted(s.attack.unique())
other = sorted(set(attacks) - set(SOLID7) - set(PARTIAL5))
regions = [("solid7", SOLID7), ("partial5", PARTIAL5), ("other13", other), ("  pure6", PURE6), ("  blur2", BLUR2),
           ("  identity", ["identity"]), ("all25", attacks)]
assert len(other) == 13 and set(PURE6 + BLUR2 + ["identity"]) <= set(other)

ref = pd.concat([pd.read_csv(EXP_D / "preprocess_calibrated_summary.csv"),
                 pd.read_csv(EXP_D / "registration_calibrated_summary.csv")], ignore_index=True)
allp = pd.concat([ref, s], ignore_index=True)
print(f"sync rows {len(s)}; n_wm per cell {sorted(s.n_wm.unique())}, n_neg {sorted(s.n_neg.unique())}")

# 1. input-handling table layout: region means (8 methods x chains), TPR@0.1% / bit accuracy
rows = []
for name, atts in regions:
    for pol in POLICIES:
        g = allp[(allp.policy == pol) & allp.attack.isin(atts)]
        rows.append({"region": name, "policy": pol, "chains": g.attack.nunique(), "tpr01": g[TP].mean(),
                     "bit": g.bit_acc.mean(), "neg_fpr01_mean": g[NF].mean(), "neg_fpr01_max": g[NF].max()})
reg = pd.DataFrame(rows)
reg.round(4).to_csv(OUT / "sync_regions.csv", index=False)
print("\n== 1. region means, TPR@0.1% (8 methods x chains)")
print(reg.pivot_table(index="region", columns="policy", values="tpr01", sort=False)[POLICIES].round(3).to_string())
print("\n   bit accuracy")
print(reg.pivot_table(index="region", columns="policy", values="bit", sort=False)[POLICIES].round(3).to_string())
print("\n   negatives: FPR@0.1% after the policy (mean / max over method x chain cells)")
print(reg[reg.region == "all25"].set_index("policy")[["neg_fpr01_mean", "neg_fpr01_max"]].round(4).T.to_string())
gap = reg[reg.region.isin(["all25", "  pure6", "solid7", "partial5"])].pivot_table(
    index="region", columns="policy", values="tpr01")
for r in gap.index:
    g = gap.loc[r]
    print(f"   {r}: share of the resize -> oracle gap closed by sync_unwarp "
          f"{(g.sync_unwarp - g.resize) / (g.oracle_realign - g.resize):.2f}, by register_sift "
          f"{(g.register_sift - g.resize) / (g.oracle_realign - g.resize):.2f}")

# 2. per method on the 50% random cut crop and per method over the 25 chains
key = "crop(keep=0.5,position=random)"
k = allp[allp.attack == key].pivot_table(index="method", columns="policy", values=TP)[POLICIES].reindex(METHODS)
kb = allp[allp.attack == key].pivot_table(index="method", columns="policy", values="bit_acc")[POLICIES].reindex(METHODS)
print(f"\n== 2. {key}, TPR@0.1% per method")
print(k.round(3).to_string())
print("   bit accuracy")
print(kb.round(3).to_string())
pm = allp.groupby(["method", "policy"])[TP].mean().unstack()[POLICIES].reindex(METHODS)
print("\n   mean TPR@0.1% over the 25 chains per method")
print(pm.round(3).to_string())
k.round(4).to_csv(OUT / "sync_crop50_random_by_method.csv")
pm.round(4).to_csv(OUT / "sync_all25_by_method.csv")

# 3. synchronization error (5x5 grid on the kept content vs the true transform), watermarked queries
lg = pd.concat(logs, ignore_index=True)
w = lg[lg.is_wm == 1]
err = w.groupby("attack").agg(n=("err_mean", "size"), err_median=("err_mean", "median"),
                              err_p90=("err_mean", lambda x: np.percentile(x, 90)),
                              within_2px=("err_mean", lambda x: (x <= 2).mean()),
                              within_4px=("err_mean", lambda x: (x <= 4).mean()),
                              sync_ms_median=("sync_ms", "median"))
err.round(3).to_csv(OUT / "sync_error_summary.csv")
print("\n== 3. SyncSeal position error (px on the 512 canvas), watermarked queries of all 8 methods")
print(err.sort_values("err_median").round(2).to_string())
for name, atts in regions:
    x = w[w.attack.isin(atts)].err_mean
    print(f"   {name:10s} median {x.median():6.2f}  p90 {np.percentile(x, 90):6.2f}  <=2px {(x <= 2).mean():.2f}")

# 4. image quality of the extra watermark
q = pd.concat(qual, ignore_index=True)
qq = q.groupby("method")[["psnr_vs_wm", "psnr_vs_cover"]].agg(["mean", "min"]).reindex(METHODS)
qq.round(2).to_csv(OUT / "sync_quality.csv")
print("\n== 4. PSNR (dB): SyncSeal-added image vs the post-hoc watermarked image / vs the clean cover")
print(qq.round(2).to_string())
print(f"   all: vs wm mean {q.psnr_vs_wm.mean():.2f} (min {q.psnr_vs_wm.min():.2f}); vs cover mean {q.psnr_vs_cover.mean():.2f}")
print(f"\nwrote {OUT}")
