"""Appendix tables and the fill heatmap, generated from the released data so every number is data-checked.

    python analysis/make_appendix_assets.py

Writes (under outputs/)
  figures/figA_fill_all.{pdf,png}  TPR@1% for every fill of the 50% masked crop and the 0.20 border, 11 methods
  tables/tab_audit.tex             the 26 audited papers
  tables/tab_chains.tex            the 149 edit chains, grouped by family
  tables/tab_lineage.tex           tau_b without the methods that share a lineage
  tables/tab_direction.tex         T50 for diagonal vs one-axis shifts, 11 methods
  tables/tab_shapes.tex            same-area squares and strips, TPR@1%, 11 methods
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, OUT  # noqa: E402

JB = DATA / "joint_benchmark"
FIG = OUT / "figures"
GEN = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
S = pd.read_csv(JB / "summary.csv")
T = "tpr@0.01"
ORDER = ["dwtdct", "mbrs", "cin", "gaussian_shading", "trustmark", "treering", "guidance_vs", "videoseal", "hidden",
         "pixelseal", "wam"]
NAME = {"dwtdct": "DWT-DCT", "mbrs": "MBRS\\dg", "cin": "CIN\\dg", "gaussian_shading": "GS", "trustmark": "TrustMark\\dg",
        "treering": "Tree-Ring", "guidance_vs": "Guidance-VS\\ddg", "videoseal": "VideoSeal", "hidden": "HiDDeN\\dg",
        "pixelseal": "PixelSeal", "wam": "WAM\\dg"}
PLAIN = {"dwtdct": "DWT-DCT", "mbrs": "MBRS†", "cin": "CIN†", "gaussian_shading": "GS", "trustmark": "TrustMark†",
         "treering": "Tree-Ring", "guidance_vs": "Guidance-VS‡", "videoseal": "VideoSeal", "hidden": "HiDDeN†",
         "pixelseal": "PixelSeal", "wam": "WAM†"}


def tex(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")
            .replace(">", "$\\rightarrow$").replace("#", "\\#"))


# 1. fill heatmap, 11 methods ---------------------------------------------------------------------------
fills = [("crop_mask(keep=0.5,position=random)", "M:0"), ("crop_mask(fill=128,keep=0.5,position=random)", "M:128"),
         ("crop_mask(fill=mean,keep=0.5,position=random)", "M:mn"), ("crop_mask(fill=255,keep=0.5,position=random)", "M:255"),
         ("crop_mask(fill=black_noise,keep=0.5,position=random)", "M:bn"),
         ("crop_mask(fill=noise,keep=0.5,position=random)", "M:noise"),
         ("crop_mask(fill=blur,keep=0.5,position=random)", "M:blur"),
         ("crop_mask(fill=cover,keep=0.5,position=random)", "M:orig"),
         ("crop_mask(fill=donor,keep=0.5,position=random)", "M:photo"),
         ("pad(fill=0,frac=0.2)", "P:0"), ("pad(fill=255,frac=0.2)", "P:255"), ("pad(fill=blur,frac=0.2)", "P:blur"),
         ("pad(fill=donor,frac=0.2)", "P:photo")]
mat = np.array([[float(S[(S.method == m) & (S.attack == a)][T].iloc[0]) for a, _ in fills] for m in ORDER])
fig, ax = plt.subplots(figsize=(7.0, 3.6))
ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
ax.axvline(8.5, color="white", lw=2.0)
ax.axvline(8.5, color="black", ls="--", lw=0.8)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.6,
                color="white" if val >= 0.58 else "#111111", fontweight="bold" if val < 0.2 else "normal")
ax.set_xticks(range(len(fills)))
ax.set_xticklabels([lbl for _, lbl in fills], rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([PLAIN[m] for m in ORDER], fontsize=7.5)
ax.set_title("TPR@1%FPR by fill: 50% masked crop (M:*) | 0.20 border (P:*)", fontsize=9)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"figA_fill_all.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. audit table (26 papers) ----------------------------
AUD = [  # display, bib key, venue, crop evaluated, form, unit, fill, unit/spec consistent
    ("HiDDeN", "zhu2018hidden", "ECCV'18", "yes", "cut (Crop) / masked (Cropout)", "area", "removed / original", "yes"),
    ("StegaStamp", "tancik2020stegastamp", "CVPR'20", "indirect", "perspective warp", "corner shift", "warped", "yes"),
    ("MBRS", "jia2021mbrs", "MM'21", "yes", "masked", "area", "white (text) / gray (code)", "no"),
    ("SSL Watermark", "fernandez2022ssl", "ICASSP'22", "yes", "cut (resized)", "scale range", "removed", "yes"),
    ("CIN", "ma2022cin", "MM'22", "yes", "masked", "area", "gray / original (Cropout)", "yes"),
    ("Yang et al.", "yang2023practical", "IEEE Access'23", "yes", "masked", "px (figure) / ratio (table)", "black", "no"),
    ("RoSteALS", "bui2023rosteals", "CVPRW'23", "training only", "cut", "unstated", "removed", "--"),
    ("Stable Signature", "fernandez2023stable", "ICCV'23", "yes", "cut", "area", "removed", "yes"),
    ("Tree-Ring", "wen2023treering", "NeurIPS'23", "yes", "cut (resized)", "area scale", "removed", "yes"),
    ("TrustMark", "bui2025trustmark", "ICCV'25", "training only", "cut", "px (244/256)", "removed", "yes"),
    ("WAVES", "an2024waves", "ICML'24", "yes", "cut (resized) / gray erasing", "removed area", "removed / gray", "yes"),
    ("Gaussian Shading", "yang2024gaussian", "CVPR'24", "yes", "masked", "area (caption) / side (code)", "black", "no"),
    ("RingID", "ci2024ringid", "ECCV'24", "yes", "cut (resized)", "area scale", "removed", "yes"),
    ("EditGuard", "zhang2024editguard", "CVPR'24", "no", "--", "--", "--", "--"),
    ("VINE / W-Bench", "lu2025wbench", "ICLR'25", "no", "--", "--", "--", "--"),
    ("WAM", "sander2025wam", "ICLR'25", "yes", "cut / splicing", "side (per axis)", "removed / photo or original", "yes"),
    ("InvisMark", "xu2025invismark", "WACV'25", "yes", "cut (resized)", "area", "removed", "yes"),
    ("VideoSeal", "fernandez2024videoseal", "arXiv'24", "yes", "cut", "side (tables) / area (figure)", "removed", "no"),
    ("WIND", "arabi2025wind", "ICLR'25", "yes", "cut (resized)", "area scale", "removed", "yes"),
    ("PixelSeal", "soucek2025pixelseal", "arXiv'25", "yes", "cut", "unitless (appendix) / area (figure)", "removed", "no"),
    ("ChunkySeal", "petrov2025chunkyseal", "arXiv'25", "yes", "cut (resized)", "removed area / side", "removed", "no"),
    ("GROW", "luo2026grow", "CVPR'26", "yes", "unstated", "unstated", "unstated", "no"),
    ("Guidance WM", "gesny2026guidance", "ICLR'26", "yes", "cut", "side (0.5 = 25\\% area)", "removed", "no"),
    ("AdvMark", "chen2026advmark", "CVPR'26", "yes", "masked (implied)", "area", "unstated", "no"),
    ("CAT", "satheesh2026cat", "arXiv'26", "yes", "cut", "side", "removed", "--"),
    ("WARP", "abud2026warp", "MM'26", "yes", "cut / masked (cropout)", "unstated (code: area)", "removed / black", "--"),
]
assert len(AUD) == 26
rows = [f"    {(f'\\citet{{{k}}}' if n == 'Yang et al.' else f'{n}~\\citep{{{k}}}')} & {v} & {e} & {f} & {u} & {fl} & {c} \\\\"
        for n, k, v, e, f, u, fl, c in AUD]  # natbib author-year: \citet avoids "Yang et al. (Yang et al., 2023)"
form = [r[4] for r in AUD if r[3] == "yes"]
n_mask = sum(f.startswith("masked") for f in form)
n_cut = sum(f.startswith("cut") and "/" not in f for f in form)
(GEN / "tab_audit.tex").write_text(
    "% generated by analysis/make_appendix_assets.py (do not edit by hand)\n"
    "\\begin{table}[h]\n  \\centering\n  \\caption{All 26 audited papers. Form is how the cropped image reaches the detector "
    "(masked: put back in place and filled; cut: passed as is, possibly resized). Consistent: whether the unit and "
    "specification agree within the paper and with its public code (--: not applicable or not verifiable).}\n"
    "  \\label{tab:audit-full}\n  \\scriptsize\n"
    "  \\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{2.6cm} l l "
    ">{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X l@{}}\n"
    "    \\toprule\n    Paper & Venue & Crop evaluated & Form & Unit & Fill & Consistent \\\\\n    \\midrule\n"
    + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabularx}\n\\end{table}\n", encoding="utf-8")
print(f"audit: crop evaluated {len(form)}, masked-only {n_mask}, cut-only {n_cut}")

# 3. the 149 chains by family -------------------------------------------------------------------------------
att = sorted(S[S.method == "wam"].attack.unique())
fam_of = S[S.method == "wam"].set_index("attack").family.to_dict()
SWEEP = {"crop_mask": "keep", "crop": "keep", "pad": "frac", "shift": "dx", "zoom": "z", "trim": "px"}


def parse(a):
    m = re.match(r"^([a-z_]+)\((.*)\)$", a)
    return (m.group(1), dict(kv.split("=") for kv in m.group(2).split(",") if kv)) if m else (a, {})


lines = []
for fam in ["identity", "crop_mask", "crop", "pad", "shift", "zoom", "trim", "aspect_crop", "story", "screenshot",
            "collage", "patch_insert", "paste_into_host", "crop_pad", "composite"]:
    chains = [a for a in att if fam_of[a] == fam]
    if fam in SWEEP:
        groups = {}
        for a in chains:
            name, p = parse(a)
            sv = p.pop(SWEEP[fam], None)
            key = ", ".join(f"{k}={v}" for k, v in sorted(p.items()))
            groups.setdefault(key, []).append(sv)
        parts = []
        for key, vals in groups.items():
            vals = sorted(vals, key=float)
            parts.append(f"{SWEEP[fam]} $\\in$ \\{{{', '.join(vals)}\\}}" + (f" ({tex(key)})" if key else ""))
        desc = "; ".join(parts)
    else:
        desc = "; ".join(tex(a) for a in chains)
    lines.append(f"    \\texttt{{{tex(fam)}}} & {len(chains)} & {desc} \\\\")
assert sum(int(l.split(" & ")[1]) for l in lines) == 149
(GEN / "tab_chains.tex").write_text(
    "% generated by analysis/make_appendix_assets.py from data/joint_benchmark/summary.csv (do not edit by hand)\n"
    "\\begin{table}[h]\n  \\centering\n  \\caption{The 149 edit chains by family. A chain with $\\rightarrow$ applies its "
    "edits in order. Fills: 0 black, 128 gray, 255 white, mean color, noise, black\\_noise (mean 8, standard deviation 4), "
    "blur, cover (the unwatermarked original at the same place), donor (another photo).}\n  \\label{tab:chains}\n"
    "  \\scriptsize\n  \\begin{tabularx}{\\textwidth}{@{}l r >{\\raggedright\\arraybackslash}X@{}}\n    \\toprule\n"
    "    Family & Chains & Parameters \\\\\n    \\midrule\n" + "\n".join(lines)
    + "\n    \\bottomrule\n  \\end{tabularx}\n\\end{table}\n", encoding="utf-8")

# 4. tau without the Meta-lineage methods ------------------------------------------------------------------
M11 = sorted(ORDER)
META = ["guidance_vs", "hidden", "pixelseal", "videoseal", "wam"]
F = S[S.method.isin(M11)].groupby(["method", "family"])[T].mean().unstack()


def tau4(ms):
    G = F.loc[ms]
    return [kendalltau(G[a], G[b])[0] for a, b in (("crop", "pad"), ("crop", "shift"), ("crop_mask", "pad"),
                                                   ("crop_mask", "shift"))]


sets = [("All 11 methods", M11), ("Without Guidance-VS\\ddg{} (same decoder as VideoSeal)", [m for m in M11 if m != "guidance_vs"]),
        ("Without Guidance-VS\\ddg{} and HiDDeN\\dg{} (30.6~dB)", [m for m in M11 if m not in ("guidance_vs", "hidden")]),
        ("Without all five Meta-lineage methods", [m for m in M11 if m not in META])]
sets += [(f"Six others + {NAME[m]}{{}}", [x for x in M11 if x not in META] + [m]) for m in META]
fmt = lambda x: f"${x:+.3f}$".replace("-", "-")  # noqa: E731
rows = [f"    {name} & {len(ms)} & " + " & ".join(fmt(v) for v in tau4(ms)) + " \\\\" for name, ms in sets]
(GEN / "tab_lineage.tex").write_text(
    "% generated by analysis/make_appendix_assets.py (do not edit by hand)\n"
    "\\begin{table}[h]\n  \\centering\n  \\caption{Kendall's $\\tau_b$ of family-mean TPR@1\\% without the methods that "
    "share a lineage (VideoSeal, PixelSeal, WAM\\dg{} and HiDDeN\\dg{} come from the same group; Guidance-VS\\ddg{} uses "
    "the VideoSeal decoder).}\n  \\label{tab:lineage}\n  \\small\n  \\begin{tabular}{@{}lrrrrr@{}}\n    \\toprule\n"
    "    Method set & $n$ & Cut vs.\\ padding & Cut vs.\\ shift & Masked vs.\\ padding & Masked vs.\\ shift \\\\\n"
    "    \\midrule\n" + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n", encoding="utf-8")

# 5. direction and shape tables -------------------------------------------------------------------------------
t50 = pd.read_csv(JB / "t50_direction.csv", index_col=0)
fmt50 = lambda v: "$>$64" if not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
rows = [f"    {NAME[m]} & {fmt50(t50.loc[m, 'diag'])} & {fmt50(t50.loc[m, 'x_only'])} & {fmt50(t50.loc[m, 'y_only'])} \\\\"
        for m in ORDER]
(GEN / "tab_direction.tex").write_text(
    "% generated by analysis/make_appendix_assets.py from joint_benchmark/t50_direction.csv (do not edit by hand)\n"
    "\\begin{table}[h]\n  \\centering\n  \\caption{T50 (px per axis, TPR@1\\%) for diagonal shifts and for shifts along one "
    "axis only (1--64~px; post-hoc methods on 500 images, in-generation methods on 300 pairs).}\n  \\label{tab:direction}\n"
    "  \\small\n  \\begin{tabular}{@{}lrrr@{}}\n    \\toprule\n    Method & Diagonal & Horizontal only & Vertical only \\\\\n"
    "    \\midrule\n" + "\n".join(rows) + "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n", encoding="utf-8")
sh = pd.read_csv(JB / "shape_by_method.csv", header=[0, 1], index_col=0)
sh.columns = sh.columns.droplevel(0)
# all 12 cut crops of the shape run: area 0.5 / 0.25 x center / random x square / 2:1 strip / 1:2 strip
chains = [f"{s} {a} {p}" for a in ("0.5", "0.25") for p in ("cent", "rand") for s in ("square", "H-strip", "V-strip")]
assert set(chains) == set(sh.columns), sorted(set(sh.columns) ^ set(chains))
rows = [f"    {NAME[m]} & " + " & ".join(f"{sh.loc[m, c]:.3f}" for c in chains) + " \\\\" for m in ORDER]
head = ("    & \\multicolumn{6}{c}{Retained area 0.5} & \\multicolumn{6}{c}{Retained area 0.25} \\\\\n"
        "    \\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
        "    & \\multicolumn{3}{c}{Center} & \\multicolumn{3}{c}{Random} & \\multicolumn{3}{c}{Center} "
        "& \\multicolumn{3}{c}{Random} \\\\\n"
        "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\n"
        "    Method" + " & Square & 2:1 & 1:2" * 4 + " \\\\\n")
(GEN / "tab_shapes.tex").write_text(
    "% generated by analysis/make_appendix_assets.py from joint_benchmark/shape_by_method.csv (do not edit by hand)\n"
    "\\begin{table}[h]\n  \\centering\n  \\caption{TPR@1\\% for the same retained area cut as a square or as a strip "
    "(2:1 strip: full width, half height; 1:2 strip: half width, full height).}\n  \\label{tab:shapes}\n  \\scriptsize\n"
    "  \\begin{adjustbox}{max width=\\textwidth}\n  \\begin{tabular}{@{}l" + "r" * len(chains) + "@{}}\n    \\toprule\n"
    + head + "    \\midrule\n" + "\n".join(rows)
    + "\n    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n", encoding="utf-8")
print("wrote", sorted(p.name for p in GEN.glob("*.tex")), "and figA_fill_all")
