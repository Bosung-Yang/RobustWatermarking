"""Generate the paper figures (.pdf + .png) from the released CSVs in data/ and the wmbench attack transforms
(no new experiments). Writes outputs/figures/. Fig. 1 also needs one watermarked image from a benchmark run
(see the README); without it, Fig. 1 is skipped.

    python analysis/generate_figures.py
"""

from __future__ import annotations

import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paths import DATA, OUT, REPO, RUNS  # noqa: E402

sys.path.insert(0, str(REPO / "wmbench"))

from wmbench.attacks import apply_chain
from wmbench.preprocess import oracle_affine, oracle_realign

EXP_DATA = DATA
OUT_DIR = OUT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# print style (Times/serif, 8-9pt labels, colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#6C757D"
C_DARK = "#222222"


def generate_fig1_overview() -> None:
    """Fig. 1 (7.16 x 2.3 in): how a cropped image reaches the detector, the (T, Z, C, F) it induces,
    and TPR@1%FPR for three methods. Thumbnails use the benchmark's own transforms on one COCO image;
    the masked crop is built from the cut crop by oracle realignment (same box, zero fill)."""
    iid = "000000000285"
    src = RUNS / "exp1" / "wm" / "pixelseal" / f"{iid}.png"  # watermarked; invisible at 46 dB
    if not src.exists():
        print(f"skip fig1_overview: needs {src} (PixelSeal-watermarked COCO image {iid} from a benchmark run)")
        return
    rgb = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
    cut_chain = [{"name": "crop", "keep": 0.5, "position": "random"}]
    pad_chain = [{"name": "pad", "frac": 0.2, "fill": 255}]
    cut = apply_chain(rgb, cut_chain, iid)
    masked = oracle_realign(cut, cut_chain, image_id=iid, canvas_hw=(512, 512), fill=0)
    padded = apply_chain(rgb, pad_chain, iid)
    M_cut, _ = oracle_affine(cut_chain, iid, cut.shape[:2])
    left, top = float(M_cut[0, 2]), float(M_cut[1, 2])
    ch, cw = cut.shape[:2]
    b = (padded.shape[0] - 512) // 2
    hd = 256
    det = {k: cv2.resize(v, (hd, hd), interpolation=cv2.INTER_AREA) for k, v in
           {"m": masked, "c": cut, "p": padded}.items()}

    summ = pd.read_csv(EXP_DATA / "joint_benchmark" / "summary.csv")

    def tpr(m, att):
        return float(summ[(summ["method"] == m) & (summ["attack"] == att)]["tpr@0.01"].iloc[0])

    cols = [("cin", "CIN†"), ("mbrs", "MBRS†"), ("pixelseal", "PixelSeal")]
    rows = [  # key, y centre, edited image, label, attack for scores, factor text
        ("m", 1.60, masked, "masked crop 50%", "crop_mask(keep=0.5,position=random)",
         r"$T{=}0,\ Z{=}1,\ C{=}0.5,\ F{=}0$"),
        ("c", 0.97, cut, "cut crop 50%", "crop(keep=0.5,position=random)",
         r"$T{\neq}0,\ Z{=}1.41,\ C{=}0.5,\ F{=}\mathrm{none}$"),
        ("p", 0.34, padded, "pad 0.2 (white)", "pad(fill=255,frac=0.2)",
         r"$T{=}0,\ Z{=}0.71,\ C{=}1,\ F{=}255$"),
    ]

    W, H = 7.16, 2.30
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def show(img, cx, cy, side, ref=512):
        h, w = img.shape[:2]
        sw, sh = side * w / ref, side * h / ref
        ax.imshow(img, extent=(cx - sw / 2, cx + sw / 2, cy - sh / 2, cy + sh / 2), interpolation="lanczos",
                  zorder=2)
        ax.add_patch(plt.Rectangle((cx - sw / 2, cy - sh / 2), sw, sh, fill=False, lw=0.5, ec="#555555", zorder=3))
        return cx - sw / 2, cx + sw / 2, cy - sh / 2, cy + sh / 2

    def arrow(p0, p1, color=C_DARK, ls="-", rad=0.0, lw=0.8):
        ax.annotate("", xy=p1, xytext=p0, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                    mutation_scale=7, connectionstyle=f"arc3,rad={rad}"))

    hdr = dict(ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK)
    ax.text(0.33, 2.17, r"$x_{\mathrm{wm}}$", **hdr)
    ax.text(1.75, 2.17, r"Edit $\Phi$", **hdr)
    ax.text(2.56, 2.17, r"Input before $R_d$", **hdr)
    ax.text(2.56, 2.03, "as is (default) | pad to canvas\nautotrim | realign", ha="center", va="center",
            fontsize=5.6, color=C_GRAY, linespacing=1.05)
    ax.text(3.36, 2.17, r"$x_{\mathrm{det}}=R_d(\cdot)$", **hdr)
    ax.text(4.55, 2.17, "TPR@1%FPR", **hdr)
    ax.text(6.25, 2.17, r"Factors vs. $R_d(x_{\mathrm{wm}})$", **hdr)
    xs_score = [4.08, 4.55, 5.02]
    for x, (_, lbl) in zip(xs_score, cols):
        ax.text(x, 2.02, lbl, ha="center", va="center", fontsize=6.6, color=C_DARK)

    # x_wm and the fan-out to the three edits
    x0, x1, y0, y1 = show(rgb, 0.33, 0.97, 0.56)
    det_side = 0.50
    for key, y, img, lbl, att, fac in rows:
        e0, e1, f0, f1 = show(img, 1.75, y, 0.46)
        arrow((x1 + 0.02, 0.97), (e0 - 0.03, y), rad=0.0)
        ax.text(1.75, f1 + 0.025, lbl, ha="center", va="bottom", fontsize=6.4, color=C_DARK)
        d0, d1, g0, g1 = show(det[key], 3.36, y, det_side, ref=hd)
        arrow((e1 + 0.03, y), (d0 - 0.03, y))
        if key == "c":  # the realign label sits above this arrow
            ax.text((e1 + d0) / 2, y - 0.035, "as is", ha="center", va="top", fontsize=6.0, color=C_GRAY)
        else:
            ax.text((e1 + d0) / 2, y + 0.035, "as is", ha="center", va="bottom", fontsize=6.0, color=C_GRAY)
        # kept content in x_det (solid) and where that content sits in R_d(x_wm) (dashed)
        s = det_side
        if key == "m":
            solid = dashed = (left / 512, top / 512, cw / 512, ch / 512)
        elif key == "c":
            solid, dashed = (0, 0, 1, 1), (left / 512, top / 512, cw / 512, ch / 512)
        else:
            f = b / padded.shape[0]
            solid, dashed = (f, f, 1 - 2 * f, 1 - 2 * f), (0, 0, 1, 1)
        for (u, v, w_, h_), col, ls in ((dashed, C_ORANGE, (0, (2.2, 1.4))), (solid, C_BLUE, "-")):
            ax.add_patch(plt.Rectangle((d0 + u * s, g1 - (v + h_) * s), w_ * s, h_ * s, fill=False, lw=0.9,
                                       ec=col, ls=ls, zorder=5))
        arrow((d1 + 0.04, y), (3.86, y))
        for x, (m, _) in zip(xs_score, cols):
            v = tpr(m, att)
            col = C_BLUE if v >= 0.9 else (C_ORANGE if v <= 0.2 else C_DARK)
            ax.text(x, y, f"{v:.3f}", ha="center", va="center", fontsize=7.4, color=col,
                    fontweight="bold" if (v >= 0.9 or v <= 0.2) else "normal")
        ax.text(5.42, y, fac, ha="left", va="center", fontsize=7.0, color=C_DARK)

    # realign branch: the cut crop put back at its position equals the zero-fill masked crop
    yc, ym = rows[1][1], rows[0][1]
    p0, p1 = (1.75 + 0.19, yc + 0.15), (3.36 - det_side / 2 - 0.03, ym - 0.17)
    arrow(p0, p1, color=C_GREEN, ls=(0, (3, 1.6)), rad=0.0, lw=0.9)
    ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
    nx, ny = -np.sin(np.radians(ang)), np.cos(np.radians(ang))
    tx, ty = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    ax.text((p0[0] + p1[0]) / 2 + 0.025 * nx + 0.08 * tx, (p0[1] + p1[1]) / 2 + 0.025 * ny + 0.08 * ty,
            "realign (oracle or registration)",
            ha="center", va="bottom", fontsize=5.9, color=C_GREEN, rotation=ang, rotation_mode="anchor", zorder=6)
    # legend for the boxes
    ax.plot([5.42, 5.56], [0.06, 0.06], color=C_BLUE, lw=0.9)
    ax.text(5.59, 0.06, r"content in $x_{\mathrm{det}}$", fontsize=5.9, va="center", color=C_DARK)
    ax.plot([6.30, 6.44], [0.06, 0.06], color=C_ORANGE, lw=0.9, ls=(0, (2.2, 1.4)))
    ax.text(6.47, 0.06, r"its place in $R_d(x_{\mathrm{wm}})$", fontsize=5.9, va="center", color=C_DARK)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_overview.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved fig1_overview.pdf and fig1_overview.png to {OUT_DIR}")


# 11 methods in the order of the tolerance table (T50, then Z50); dashed = alignment-bound (DWT-DCT, MBRS, CIN, GS).
FACTOR_METHODS = [
    ("dwtdct", "DWT-DCT", C_DARK, "--", "x"),
    ("mbrs", "MBRS†", C_GRAY, "--", "v"),
    ("cin", "CIN†", C_SKY, "--", "^"),
    ("gaussian_shading", "GS", "#999933", "--", "<"),
    ("trustmark", "TrustMark†", C_YELLOW, "-", "s"),
    ("treering", "Tree-Ring", "#332288", "-", ">"),
    ("guidance_vs", "Guidance-VS‡", C_ORANGE, "-", "D"),
    ("videoseal", "VideoSeal", C_BLUE, "-", "o"),
    ("hidden", "HiDDeN†", C_PURPLE, "-", "P"),
    ("pixelseal", "PixelSeal", C_GREEN, "-", "*"),
    ("wam", "WAM†", "#882255", "-", "h"),
]


def generate_fig2_factors() -> None:
    """Fig. 2 (7.16 x 2.3 in): single-factor controls (a) shift T, (b) zoom Z, (c) kept area C, (d) fill F."""
    jb = EXP_DATA / "joint_benchmark"
    shift = pd.read_csv(jb / "curve_shift.csv").set_index("dx").sort_index()
    zoom = pd.read_csv(jb / "curve_zoom.csv").set_index("z").sort_index()
    mask = pd.read_csv(jb / "curve_mask_black.csv").set_index("keep").sort_index(ascending=False)
    summ = pd.read_csv(jb / "summary.csv")

    # 5 columns: a spacer before (d) keeps the heatmap's method labels off panel (c)
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.3),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 0.34, 1.30], "wspace": 0.26})
    axes[3].axis("off")
    axes = [axes[0], axes[1], axes[2], axes[4]]

    def draw_curves(ax, df: pd.DataFrame) -> None:
        x = df.index.values.astype(float)
        for key, lbl, clr, ls, mk in FACTOR_METHODS:
            y = df[key].values.astype(float)
            ok = np.isfinite(y)
            ax.plot(x[ok], y[ok], color=clr, linestyle=ls, marker=mk, markersize=2.6,
                    linewidth=1.0, label=lbl)
        ax.axhline(0.5, color="#999999", linestyle=":", linewidth=0.8)
        ax.set_ylim(-0.04, 1.05)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # (a) Shift T: diagonal shift with zero-filled edge
    ax = axes[0]
    draw_curves(ax, shift)
    ax.set_xscale("symlog", linthresh=1.0)
    ticks = [0, 1, 4, 16, 64]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xticks([2, 8, 32], minor=True)
    ax.set_xlim(-0.1, 72)
    ax.set_xlabel("Diagonal shift (px)")
    ax.set_ylabel("TPR@1%FPR")
    ax.set_title("(a) Shift $T$", fontweight="bold")

    # (b) Zoom Z: center zoom back to the original size. x = zoom-in Z-1 in percent on a symlog axis,
    # so the 1-3% cliff of the alignment-bound methods is visible next to the 2x end.
    ax = axes[1]
    zoom_pct = zoom.copy()
    zoom_pct.index = (zoom_pct.index.values.astype(float) - 1.0) * 100.0
    draw_curves(ax, zoom_pct)
    ax.set_xscale("symlog", linthresh=0.5, linscale=0.4)
    zticks = [0, 1, 3, 10, 30, 100]
    ax.set_xticks(zticks)
    ax.set_xticklabels([str(t) for t in zticks])
    ax.set_xticks([0.5, 2, 5, 20, 50], minor=True)
    ax.set_xlim(-0.05, 260)
    ax.set_xlabel("Zoom-in $Z-1$ (%)")
    ax.set_title("(b) Zoom $Z$", fontweight="bold")
    # vertical label in the free strip right of the last point, beside the Guidance-VS spike at Z = 2.0
    ax.text(170, 0.47, "CenterCrop(0.5)", rotation=90, ha="center", va="center", fontsize=5.4,
            color=C_ORANGE, fontweight="bold")
    ax.tick_params(labelleft=False)

    # (c) Kept area C: zero-filled masked crop, pixels stay in place (T=0, Z=1)
    ax = axes[2]
    draw_curves(ax, mask)
    ax.set_xlim(0.95, 0.05)
    ax.set_xticks([0.9, 0.75, 0.5, 0.25, 0.1])
    ax.set_xticklabels(["0.9", "0.75", "0.5", "0.25", "0.1"])
    ax.set_xlabel("Kept area (zero-fill mask)")
    ax.set_title("(c) Kept area $C$", fontweight="bold")
    ax.tick_params(labelleft=False)

    # (d) Fill F: same kept area / border width, only the fill changes
    ax = axes[3]
    methods = [("cin", "CIN†"), ("wam", "WAM†"), ("videoseal", "VideoSeal"),
               ("pixelseal", "PixelSeal"), ("guidance_vs", "Guidance-VS‡")]
    attacks = [
        ("crop_mask(keep=0.5,position=random)", "M:0"),
        ("crop_mask(fill=128,keep=0.5,position=random)", "M:128"),
        ("crop_mask(fill=mean,keep=0.5,position=random)", "M:mn"),
        ("crop_mask(fill=255,keep=0.5,position=random)", "M:255"),
        ("crop_mask(fill=black_noise,keep=0.5,position=random)", "M:bn"),
        ("pad(fill=0,frac=0.2)", "P:0"),
        ("pad(fill=255,frac=0.2)", "P:255"),
        ("pad(fill=blur,frac=0.2)", "P:blur"),
    ]
    mat = np.zeros((len(methods), len(attacks)))
    for i, (m, _) in enumerate(methods):
        for j, (att, _) in enumerate(attacks):
            sub = summ[(summ["method"] == m) & (summ["attack"] == att)]["tpr@0.01"]
            assert len(sub) == 1, (m, att)
            mat[i, j] = float(sub.iloc[0])
    ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.axvline(4.5, color="white", linewidth=2.0)
    ax.axvline(4.5, color="black", linestyle="--", linewidth=0.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                    color="white" if v >= 0.58 else "#111111", fontweight="bold" if v < 0.20 else "normal")
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels([lbl for _, lbl in attacks], rotation=40, ha="right", fontsize=6.3)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([lbl for _, lbl in methods], fontsize=6.6)
    ax.set_title("(d) Fill $F$ (mask 0.5 | border 0.2)", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.065), ncol=9, frameon=False,
               fontsize=6.2, columnspacing=0.9, handlelength=1.9, handletextpad=0.35)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.84, bottom=0.24)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_factors.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig2_factors.pdf and fig2_factors.png to {OUT_DIR}")


def generate_fig3_preprocess_oracle() -> None:
    """Fig. 3 (7.16 x 2.25 in): (a) Exp D Regime-Grouped Bar, (b) Oracle vs Zero-Mask Scatter."""
    # one detection rule for the whole paper (score > thr, as in Table 3); see recompute_table5_gt.py
    pcs = pd.read_csv(EXP_DATA / "exp_d_preprocess" / "preprocess_calibrated_summary_gt.csv")
    summ = pd.read_csv(EXP_DATA / "joint_benchmark" / "summary.csv")

    solid7 =["pad(fill=0,frac=0.2)", "pad(fill=255,frac=0.05)", "pad(fill=255,frac=0.2)",
              "story(fill=0)", "story(fill=255)", "story(fill=255)>jpeg(q=80)", "screenshot(scale=0.8)"]
    partial5 = ["crop_pad(anchor=center,fill=0,keep=0.5,position=random)",
                "crop_pad(anchor=center,fill=255,keep=0.5,position=random)",
                "crop_pad(anchor=topleft,fill=0,keep=0.5,position=random)", "shift(dx=16)", "shift(dx=4)"]
    pure6 = ["aspect_crop(ratio=0.5625)", "aspect_crop(ratio=0.8)", "crop(keep=0.5,position=center)",
             "crop(keep=0.5,position=random)", "crop(keep=0.75,position=random)", "crop(keep=0.9,position=random)"]
    blur2 = ["pad(fill=blur,frac=0.2)", "story(fill=blur)"]
    regimes = [
        ("Solid\n(7)", solid7),
        ("Partial\n(5)", partial5),
        ("Plain Cut\n(6)", pure6),
        ("Blur\n(2)", blur2),
        ("Unedited\n(1)", ["identity"]),
    ]
    policies = [
        ("resize", "resize", C_GRAY),
        ("pad_center", "pad_center", C_YELLOW),
        ("autotrim", "autotrim", C_ORANGE),
        ("oracle_realign", "Oracle", C_BLUE),
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.16, 2.25),
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.42}
    )

    # --- Panel (a): Regime-Grouped Bar Chart ---
    ax = axes[0]
    x = np.arange(len(regimes))
    w = 0.19
    for idx, (pol, lbl, clr) in enumerate(policies):
        vals = [pcs[(pcs["attack"].isin(atts)) & (pcs["policy"] == pol)]["tpr_at_0.001_pool"].mean() for _, atts in regimes]
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=clr, edgecolor="black", linewidth=0.45, alpha=0.92)
        if pol == "autotrim":
            base = pcs[(pcs["attack"].isin(solid7)) & (pcs["policy"] == "resize")]["tpr_at_0.001_pool"].mean()
            ax.text(bars[0].get_x() + w / 2, vals[0] + 0.03, f"+{100 * (vals[0] - base):.1f}pp", ha="center", va="bottom",
                    fontsize=6.3, fontweight="bold", color=C_ORANGE)
            # the arrow points at the 8-method average bar (-2.2 pp); CIN/MBRS alone drop 8.0 pp
            ax.annotate("avg. -2.2pp\nCIN†/MBRS†\n-8.0pp", xy=(bars[4].get_x() + w / 2, vals[4]),
                        xytext=(2.47, 0.36), fontsize=6.0, color=C_ORANGE, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.85, connectionstyle="arc3,rad=0.12"),
                        bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5EE", ec=C_ORANGE, lw=0.55))

    ax.set_xticks(x)
    ax.set_xticklabels([r for r, _ in regimes])
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("TPR@0.1%FPR (8 Post-hoc Avg.)")
    ax.set_title("(a) Input Handling by Frame Type", fontweight="bold", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4, frameon=False,
              fontsize=6.8, columnspacing=0.9, handlelength=1.1, handletextpad=0.35)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (b): 50% random cut crop fed as is -> realigned (oracle; SIFT registration to the original),
    # vs zero-fill mask ---
    ax = axes[1]
    reg_path = EXP_DATA / "exp_d_preprocess" / "registration_calibrated_summary_gt.csv"
    reg = pd.read_csv(reg_path) if reg_path.exists() else None
    sync_path = EXP_DATA / "exp_d_preprocess" / "sync_calibrated_summary_gt.csv"
    sync = pd.read_csv(sync_path) if sync_path.exists() else None
    rows = [("cin", "CIN†"), ("mbrs", "MBRS†"), ("trustmark", "TrustMark†"), ("dwtdct", "DWT-DCT"),
            ("hidden", "HiDDeN†"), ("wam", "WAM†"), ("videoseal", "VideoSeal"), ("pixelseal", "PixelSeal")]
    cut = "crop(keep=0.5,position=random)"
    for i, (m, lbl) in enumerate(rows):
        y = len(rows) - 1 - i
        mk = float(summ[(summ["method"] == m) & (summ["attack"] == "crop_mask(keep=0.5,position=random)")]["tpr@0.001"].iloc[0])
        before = float(pcs[(pcs["method"] == m) & (pcs["policy"] == "resize") & (pcs["attack"] == cut)]["tpr_at_0.001_pool"].iloc[0])
        after = float(pcs[(pcs["method"] == m) & (pcs["policy"] == "oracle_realign") & (pcs["attack"] == cut)]["tpr_at_0.001_pool"].iloc[0])
        if abs(after - before) > 0.03:
            ax.annotate("", xy=(after, y), xytext=(before, y),
                        arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=0.9, shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
        ax.scatter(before, y, s=28, facecolor="white", edgecolor=C_DARK, linewidth=0.9, zorder=4,
                   label="Cut crop fed as is" if i == 0 else None)
        ax.scatter(after, y, s=30, color=C_BLUE, edgecolor="black", linewidth=0.5, zorder=5,
                   label="Oracle realignment" if i == 0 else None)
        if reg is not None:
            rv = float(reg[(reg["method"] == m) & (reg["attack"] == cut)]["tpr_at_0.001_pool"].iloc[0])
            ax.scatter(rv, y, s=11, marker="D", color=C_GREEN, edgecolor="white", linewidth=0.4, zorder=6,
                       label="SIFT registration to original" if i == 0 else None)
        if sync is not None:  # blind synchronization (SyncSeal, public unwarp), no original needed
            sv = float(sync[(sync["method"] == m) & (sync["policy"] == "sync_unwarp") & (sync["attack"] == cut)]["tpr_at_0.001_pool"].iloc[0])
            ax.scatter(sv, y, s=22, marker="^", color=C_PURPLE, edgecolor="black", linewidth=0.4, zorder=6,
                       label="SyncSeal (no original)" if i == 0 else None)
        ax.scatter(mk, y, s=30, marker="x", color=C_ORANGE, linewidth=1.1, zorder=7,
                   label="Zero-fill masked crop" if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lbl for _, lbl in rows][::-1], fontsize=6.6)
    ax.set_xlim(-0.05, 1.08)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("TPR@0.1%FPR (50% random-position crop)")
    ax.set_title("(b) Realigning Cut Crops", fontweight="bold", pad=25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.24), ncol=2, frameon=False,
              fontsize=5.8, columnspacing=0.7, handlelength=1.0, handletextpad=0.3, labelspacing=0.2)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.22)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig3_preprocess_oracle.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig3_preprocess_oracle.pdf and fig3_preprocess_oracle.png to {OUT_DIR}")


if __name__ == "__main__":
    generate_fig1_overview()  # skipped without the benchmark image
    generate_fig2_factors()
    generate_fig3_preprocess_oracle()
