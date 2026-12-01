"""Recompute every input-handling summary with one detection rule, score > thr (the rule used throughout the
paper; the original summaries counted score >= thr, which differs only for DWT-DCT, whose scores come in steps
of 1/48). Prints the region means of the input-handling table and the numbers quoted in the text.

    python analysis/recompute_table5_gt.py [--write]

--write stores the '>' versions as outputs/exp_d_preprocess/*_gt.csv (the released copies are in
data/exp_d_preprocess/). Also prints the literature-audit summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, OUT  # noqa: E402

EXP_D = DATA / "exp_d_preprocess"
THR = pd.read_csv(DATA / "joint_benchmark" / "thresholds.csv")
METHODS = ["cin", "mbrs", "dwtdct", "hidden", "trustmark", "wam", "videoseal", "pixelseal"]
SOLID7 = ["pad(fill=0,frac=0.2)", "pad(fill=255,frac=0.05)", "pad(fill=255,frac=0.2)", "story(fill=0)",
          "story(fill=255)", "story(fill=255)>jpeg(q=80)", "screenshot(scale=0.8)"]
PARTIAL5 = ["crop_pad(anchor=center,fill=0,keep=0.5,position=random)",
            "crop_pad(anchor=center,fill=255,keep=0.5,position=random)",
            "crop_pad(anchor=topleft,fill=0,keep=0.5,position=random)", "shift(dx=16)", "shift(dx=4)"]
PURE6 = ["aspect_crop(ratio=0.5625)", "aspect_crop(ratio=0.8)", "crop(keep=0.5,position=center)",
         "crop(keep=0.5,position=random)", "crop(keep=0.75,position=random)", "crop(keep=0.9,position=random)"]
BLUR2 = ["pad(fill=blur,frac=0.2)", "story(fill=blur)"]
FOUR = ["trim(px=8,side=left)", "trim(px=32,side=left)", "zoom(z=1.05)", "zoom(z=1.2)"]
POL = ["resize", "pad_tl", "pad_center", "autotrim", "sync_none", "sync_unwarp", "sync_fine", "sync_oracle",
       "oracle_realign", "register_sift"]


def calibrate(raw: pd.DataFrame, method: str, strict: bool) -> pd.DataFrame:
    t = THR[THR["method"] == method].set_index("fpr")["thr"]
    rows = []
    for (pol, att), g in raw.groupby(["policy", "attack"]):
        wm, neg = g[g["is_wm"] == 1], g[g["is_wm"] == 0]
        sw, sn = wm["score"].astype(float), neg["score"].astype(float)
        hit = (lambda s, x: s > x) if strict else (lambda s, x: s >= x)
        rows.append({"method": method, "policy": pol, "attack": att, "family": g["family"].iloc[0],
                     "n_wm": len(wm), "n_neg": len(neg), "bit_acc": wm["bit_acc"].astype(float).mean(),
                     "tpr_at_0.01_pool": float(hit(sw, t[0.01]).mean()),
                     "tpr_at_0.001_pool": float(hit(sw, t[0.001]).mean()),
                     "neg_fpr_at_0.01_pool": float(hit(sn, t[0.01]).mean()) if len(sn) else np.nan,
                     "neg_fpr_at_0.001_pool": float(hit(sn, t[0.001]).mean()) if len(sn) else np.nan,
                     "mean_ms": wm["ms"].astype(float).mean()})
    return pd.DataFrame(rows)


def load(strict: bool) -> pd.DataFrame:
    out = []
    for m in METHODS:
        for sub in ("raw", "raw_reg", "raw_sync"):
            f = EXP_D / sub / f"{m}.csv"
            out.append(calibrate(pd.read_csv(f, dtype={"image_id": str}), m, strict))
    return pd.concat(out, ignore_index=True)


ge, gt = load(False), load(True)
key = ["method", "policy", "attack"]
m = ge.merge(gt, on=key, suffixes=("_ge", "_gt"))
d = (m["tpr_at_0.001_pool_ge"] - m["tpr_at_0.001_pool_gt"]).abs()
print(f"cells: {len(m)}, changed TPR@0.1% cells: {(d > 0).sum()} (methods: {sorted(m[d > 0].method.unique())}), "
      f"max change {d.max():.3f}")
regions = [("solid7", SOLID7), ("partial5", PARTIAL5), ("other13", sorted(set(gt.attack) - set(SOLID7) - set(PARTIAL5))),
           ("  pure6", PURE6), ("  blur2", BLUR2), ("  identity", ["identity"]), ("all25", sorted(set(gt.attack))),
           ("four", FOUR)]
for name, s in (("'>=' (original)", ge), ("'>' (unified)", gt)):
    t = pd.DataFrame({r: s[s.attack.isin(a)].groupby("policy")["tpr_at_0.001_pool"].mean() for r, a in regions}).T[POL]
    b = pd.DataFrame({r: s[s.attack.isin(a)].groupby("policy")["bit_acc"].mean() for r, a in regions}).T[POL]
    print(f"\n== region means TPR@0.1%, {name}")
    print(t.round(3).to_string())
    if name.startswith("'>'"):
        print("   bit accuracy (unchanged by the rule)")
        print(b.round(3).to_string())
        reg_gt = t
# numbers quoted in the text and the Fig. 3 caption
g = gt
ident = g[g.attack == "identity"].pivot_table(index="method", columns="policy", values="tpr_at_0.001_pool")
solid = g[g.attack.isin(SOLID7)].groupby("policy")["tpr_at_0.001_pool"].mean()
print(f"\nautotrim on solid frames: {solid.resize:.3f} -> {solid.autotrim:.3f}, +{100 * (solid.autotrim - solid.resize):.1f} pp")
print(f"autotrim on identity: 8-method mean -{100 * (ident.resize.mean() - ident.autotrim.mean()):.1f} pp; "
      f"CIN/MBRS mean -{100 * (ident.loc[['cin', 'mbrs'], 'resize'].mean() - ident.loc[['cin', 'mbrs'], 'autotrim'].mean()):.1f} pp")
pure = g[g.attack.isin(PURE6)].groupby("policy")["tpr_at_0.001_pool"].mean()
print(f"plain cut range over policies: {pure[['resize', 'pad_tl', 'pad_center', 'autotrim', 'oracle_realign', 'register_sift']].min():.3f}"
      f"-{pure[['resize', 'pad_tl', 'pad_center', 'autotrim', 'oracle_realign', 'register_sift']].max():.3f}")
c50 = g[g.attack == "crop(keep=0.5,position=random)"].pivot_table(index="method", columns="policy", values="tpr_at_0.001_pool")
print("crop 0.5 random per method:\n", c50[["resize", "sync_unwarp", "oracle_realign", "register_sift"]].round(3).to_string())
wp = g[(g.attack == "crop_pad(anchor=center,fill=255,keep=0.5,position=random)") & (g.method == "pixelseal")].set_index("policy")
print(f"PixelSeal white crop_pad: oracle {wp.loc['oracle_realign', 'tpr_at_0.001_pool']:.3f}, registration {wp.loc['register_sift', 'tpr_at_0.001_pool']:.3f}")
vs = g[g.method == "videoseal"].groupby("policy")["tpr_at_0.001_pool"].mean()
print(f"VideoSeal 25-chain mean: resize {vs.resize:.3f}, sync_none {vs.sync_none:.3f}")
neg = g.groupby("policy")["neg_fpr_at_0.001_pool"].agg(["mean", "max"]).loc[POL]
print("negatives FPR@0.1% after each policy:\n", neg.round(4).T.to_string())

if "--write" in sys.argv:
    dst = OUT / "exp_d_preprocess"
    dst.mkdir(parents=True, exist_ok=True)
    for pols, name in ((["resize", "pad_tl", "pad_center", "autotrim", "oracle_realign"], "preprocess_calibrated_summary_gt.csv"),
                       (["register_sift"], "registration_calibrated_summary_gt.csv"),
                       (["sync_none", "sync_unwarp", "sync_fine", "sync_oracle"], "sync_calibrated_summary_gt.csv")):
        gt[gt.policy.isin(pols)].to_csv(dst / name, index=False)
    print(f"wrote *_gt.csv to {dst}")

# literature-audit summary
a = pd.read_csv(DATA / "literature_audit" / "crop_audit.csv")
pa = a["preserves_alignment"].fillna("NA").astype(str)
masked = pa.str.match(r"^yes")
cut = pa.eq("no")
both = pa.str.contains("/")
uc = a["unit_consistent_within_paper"].fillna("NA").astype(str)
print(f"\naudit: {len(a)} papers; crop evaluated (yes/train_only/indirect): "
      f"{a.crop_evaluated.isin(['yes', 'train_only', 'indirect']).sum()}")
print(f"  form: masked only {masked.sum()}, cut only {cut.sum()}, both {both.sum()}, other {len(a) - masked.sum() - cut.sum() - both.sum()}")
print("  cut-only rows:", a.loc[cut, ["paper", "crop_evaluated", "operator_type"]].to_string(index=False))
print(f"  unit/spec inconsistent or unstated within paper or vs code: {uc.str.startswith('no').sum()}, "
      f"consistent: {uc.str.startswith('yes').sum()}, NA/unverified: {(~uc.str.startswith('no') & ~uc.str.startswith('yes')).sum()}")
print("  verification scope:", a.verification_scope.value_counts().to_dict())
