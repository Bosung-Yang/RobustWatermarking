"""Re-run each method under the evaluation protocol of the paper it is compared against, and
compare with the numbers reported there.

Every protocol lists (label, attack chain, reported value) using the original code's attack
definitions (wmbench.attacks.orig_*), plus the metric the paper reports:
  bit_acc  mean bit accuracy on watermarked images
  msg_acc  fraction of watermarked images decoded without any bit error
  auc      ROC AUC between watermarked and unwatermarked images under the same attack (Tree-Ring)

Sources (numbers transcribed from the PDFs, see `source`):
  VideoSeal  arXiv 2412.09492, Table 9 (COCO, per-attack bit accuracy) and Table 5 (image PSNR)
  PixelSeal  arXiv 2512.16874, Table 1 (SA-1b identity bit acc) and Table 2 (PSNR, Meta AI images)
  Tree-Ring  arXiv 2305.20030, Table 2 (Tree-Ring_Rings AUC per attack, SD v2)
  Gaussian Shading arXiv 2404.04956, Table 6 (bit accuracy per attack, SD v2.1 column)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import auc, load_meta, load_results


def vs(op, v=0.0):
    return [{"name": "orig_videoseal", "op": op, "v": v}]


# VideoSeal Table 9 (COCO): HiDDeN, MBRS, CIN, TrustMark, WAM
_VS_T9 = {
    "Identity": (vs("identity"), [1.00, 0.99, 1.00, 1.00, 1.00]),
    "HorizontalFlip": (vs("hflip"), [0.69, 0.50, 0.50, 1.00, 1.00]),
    "Rotate 5": (vs("rotate", 5), [0.93, 0.50, 0.50, 0.64, 0.99]),
    "Rotate 10": (vs("rotate", 10), [0.84, 0.50, 0.50, 0.51, 0.77]),
    "Rotate 45": (vs("rotate", 45), [0.49, 0.50, 0.50, 0.50, 0.50]),
    "Resize 0.32": (vs("resize", 0.32), [0.83, 0.90, 1.00, 1.00, 1.00]),
    "Resize 0.55": (vs("resize", 0.55), [0.97, 0.97, 1.00, 1.00, 1.00]),
    "Crop 0.55": (vs("crop", 0.55), [0.57, 0.50, 0.50, 0.50, 0.98]),
    "Crop 0.71": (vs("crop", 0.71), [0.77, 0.50, 0.50, 0.55, 0.99]),
    "Crop 0.84": (vs("crop", 0.84), [0.93, 0.50, 0.50, 1.00, 1.00]),
    "Brightness 0.5": (vs("brightness", 0.5), [0.95, 0.96, 1.00, 1.00, 1.00]),
    "Brightness 1.5": (vs("brightness", 1.5), [0.99, 0.93, 1.00, 0.96, 1.00]),
    "Contrast 0.5": (vs("contrast", 0.5), [0.94, 0.97, 1.00, 1.00, 1.00]),
    "Contrast 1.5": (vs("contrast", 1.5), [1.00, 0.93, 1.00, 0.96, 1.00]),
    "JPEG 50": (vs("jpeg", 50), [0.99, 0.97, 0.98, 0.99, 0.99]),
    "JPEG 80": (vs("jpeg", 80), [0.99, 0.98, 1.00, 1.00, 1.00]),
    "GaussianBlur 5": (vs("gaussian_blur", 5), [0.93, 0.96, 1.00, 1.00, 1.00]),
    "GaussianBlur 13": (vs("gaussian_blur", 13), [0.75, 0.84, 1.00, 1.00, 1.00]),
    "MedianFilter 5": (vs("median_filter", 5), [0.89, 0.93, 1.00, 1.00, 1.00]),
}
_VS_ORDER = ["hidden", "mbrs", "cin", "trustmark", "wam"]
_VS_PSNR = {"hidden": 30.36, "mbrs": 45.60, "cin": 44.90, "trustmark": 42.09, "wam": 39.86}


def _videoseal_protocol(name: str) -> dict:
    i = _VS_ORDER.index(name)
    return {
        "source": "VideoSeal (arXiv 2412.09492) Table 9 COCO / Table 5 PSNR",
        "images": "reuse",  # exp1 watermarked COCO images
        "metric": "bit_acc",
        "attacks": [(lab, ch, vals[i]) for lab, (ch, vals) in _VS_T9.items()],
        "psnr": _VS_PSNR[name],
    }


PROTOCOLS: dict[str, dict] = {n: _videoseal_protocol(n) for n in _VS_ORDER}

PROTOCOLS["videoseal"] = {
    "source": "PixelSeal (arXiv 2512.16874) Table 1 (SA-1b) / Table 2 (PSNR, Meta AI images)",
    "images": "reuse", "metric": "bit_acc",
    "attacks": [("Identity", [], 0.99)],
    "psnr": 48.7,
}
PROTOCOLS["pixelseal"] = {
    "source": "PixelSeal (arXiv 2512.16874) Table 1 (SA-1b) / Table 2 (PSNR, Meta AI images)",
    "images": "reuse", "metric": "bit_acc",
    "attacks": [("Identity", [], 1.00)],
    "psnr": 48.9,
}

PROTOCOLS["treering"] = {
    "source": "Tree-Ring (arXiv 2305.20030) Table 2, Tree-Ring_Rings, SD v2 (AUC)",
    "images": "reuse", "metric": "auc",
    "attacks": [
        ("Clean", [], 1.000),
        ("Rotation 75", [{"name": "orig_rotate", "deg": 75}], 0.935),
        ("JPEG 25", [{"name": "jpeg", "q": 25}], 0.999),
        ("Crop&Scale 0.75", [{"name": "orig_resized_crop", "scale": 0.75, "ratio": 0.75}], 0.961),
        ("Blur r=4", [{"name": "orig_pil_blur", "radius": 4}], 0.999),
        ("Noise std=0.1", [{"name": "orig_noise_wrap", "std": 0.1}], 0.944),
        ("ColorJitter 6", [{"name": "orig_color_jitter", "brightness": 6}], 0.983),
    ],
    "summary": ("Avg (incl. clean)", 0.975),
}

PROTOCOLS["gaussian_shading"] = {
    "source": "Gaussian Shading (arXiv 2404.04956) Table 6, SD v2.1 (bit accuracy)",
    "images": "reuse", "metric": "bit_acc",
    "attacks": [
        ("No attack", [], 0.9999),
        ("JPEG 25", [{"name": "jpeg", "q": 25}], 0.9872),
        ("RandCrop 0.6", [{"name": "orig_crop_mask_side", "ratio": 0.6}], 0.9669),
        ("RandDrop 0.8", [{"name": "orig_drop_side", "ratio": 0.8}], 0.9649),
        ("GauBlur r=4", [{"name": "orig_pil_blur", "radius": 4}], 0.9858),
        ("MedFilter k=7", [{"name": "orig_pil_median", "k": 7}], 0.9990),
        ("GauNoise 0.05", [{"name": "orig_noise_wrap", "std": 0.05}], 0.9592),
        ("S&P 0.05", [{"name": "orig_sp_elementwise", "p": 0.05}], 0.9385),
        ("Resize 0.25", [{"name": "orig_resize_restore", "ratio": 0.25}], 0.9976),
        ("Brightness 6", [{"name": "orig_color_jitter", "brightness": 6}], 0.9527),
    ],
    "summary": ("Adversarial avg (excl. None)", 0.9724),
}


def protocol_root(run_root, name: str) -> Path:
    return Path(run_root) / "paper_check"


def prepare_resized_covers(run_root, size: int) -> Path:
    """Covers resized to `size` for protocols evaluated at a different resolution (own run dir)."""
    from .utils import center_square_resize, load_rgb, save_png

    root = Path(run_root) / "paper_check" / f"res{size}"
    out = root / "data" / "covers"
    if not out.exists() or not any(out.glob("*.png")):
        for p in sorted((Path(run_root) / "data" / "covers").glob("*.png")):
            save_png(center_square_resize(load_rgb(p), size), out / p.name)
        (root / "data" / "donors").mkdir(parents=True, exist_ok=True)
    return root


def run_protocol(method, run_root, limit: int | None = None) -> Path:
    """Embed if needed (own-resolution protocols), then attack+detect with the paper's attacks.
    Results go to <run_root>/paper_check/results/ (or the resized run dir), never to results/."""
    from . import pipeline

    proto = PROTOCOLS[method.name]
    chains = [ch for _, ch, _ in proto["attacks"]]
    if proto["images"] == "reuse":
        root, out = Path(run_root), Path(run_root) / "paper_check" / "results"
    else:
        root = prepare_resized_covers(run_root, proto["images"])
        pipeline.embed_posthoc(method, root, limit=limit)
        out = root / "results"
    return pipeline.attack_detect(method, root, chains, limit=limit, results_dir=out)


def compare(run_root, names: list[str] | None = None) -> pd.DataFrame:
    """One row per (method, paper attack): reported value, our value, difference."""
    from .attacks import chain_name

    rows = []
    for name in names or list(PROTOCOLS):
        proto = PROTOCOLS[name]
        if proto["images"] == "reuse":
            df_root, sub, meta_root = run_root, "paper_check/results", run_root
        else:
            df_root = Path(run_root) / "paper_check" / f"res{proto['images']}"
            sub, meta_root = "results", df_root
        try:
            df = load_results(df_root, [name], subdir=sub)
        except FileNotFoundError:
            continue
        metric = proto["metric"]
        ours_vals = []
        for label, chain, reported in proto["attacks"]:
            g = df[df.attack == chain_name(chain)]
            wm, neg = g[g.is_wm == 1], g[g.is_wm == 0]
            if not len(wm):
                continue
            if metric == "auc":
                ours = auc(wm["score"].values, neg["score"].values)
            elif metric == "msg_acc":
                ours = float((wm["bit_acc"] == 1.0).mean())
            else:
                ours = float(wm["bit_acc"].mean())
            ours_vals.append((label, ours, reported))
            rows.append({"method": name, "attack": label, "metric": metric, "reported": reported,
                         "ours": round(ours, 4), "diff": round(ours - reported, 4), "n": len(wm),
                         "source": proto["source"]})
        if "summary" in proto and ours_vals:
            lab, rep = proto["summary"]
            vals = [o for l, o, _ in ours_vals if not (lab.startswith("Adversarial") and l in ("No attack", "Clean"))]
            rows.append({"method": name, "attack": lab, "metric": metric, "reported": rep,
                         "ours": round(float(np.mean(vals)), 4), "diff": round(float(np.mean(vals)) - rep, 4),
                         "n": "", "source": proto["source"]})
        if "psnr" in proto:
            try:
                meta = load_meta(meta_root, name)
                p = float(meta["psnr"].replace(np.inf, np.nan).mean())
                rows.append({"method": name, "attack": "PSNR (dB)", "metric": "psnr", "reported": proto["psnr"],
                             "ours": round(p, 2), "diff": round(p - proto["psnr"], 2), "n": len(meta),
                             "source": proto["source"]})
            except (FileNotFoundError, ValueError):
                pass
    return pd.DataFrame(rows)
