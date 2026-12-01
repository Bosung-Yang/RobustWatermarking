"""Experiment I: Mechanistic probe of PixelSeal / VideoSeal / WAM border & fill sensitivity.

Hooks the pre-pool spatial decoder logits `u` of shape (1, 1 + nbits, H_u, W_u) and encoder GRN
activations to decompose why flat fills (`0`, `128`) fail on `crop_mask` yet pass on `pad`, while
textured fills (`blur`, `donor`) invert that pattern.
"""

from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import torch

from .attacks import AttackContext, _crop_box, apply_chain, chain_name
from .methods.base import to_tensor01
from .pipeline import _score_row
from .utils import load_rgb, message_for, stable_seed

PROBE_CHAINS: list[list[dict]] = [
    [],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": 0}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": 128}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": 255}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": "black_noise"}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": "blur"}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": "donor"}],
    [{"name": "crop_mask", "keep": 0.5, "position": "random", "fill": "cover"}],
    [{"name": "pad", "frac": 0.2, "fill": 0}],
    [{"name": "pad", "frac": 0.2, "fill": 255}],
    [{"name": "pad", "frac": 0.2, "fill": "blur"}],
    [{"name": "pad", "frac": 0.2, "fill": "donor"}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "center", "fill": 0}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "topleft", "fill": 0}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "center", "fill": "donor"}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "topleft", "fill": "donor"}],
]


def kept_mask_for_chain(h: int, w: int, chain: list[dict], image_id: str, salt: str = "") -> np.ndarray:
    """Return boolean mask of watermark-bearing pixels on the attacked canvas."""
    if not chain:
        return np.ones((h, w), dtype=bool)
    spec = chain[0]
    op = spec["name"]
    params = {k: v for k, v in spec.items() if k != "name"}
    cname = chain_name(chain)
    rng = np.random.default_rng(stable_seed("attack", salt, image_id, cname, 0))
    if op == "crop_mask":
        top, left, ch, cw = _crop_box(h, w, params.get("keep", 0.5), rng, params.get("position", "random"))
        m = np.zeros((h, w), dtype=bool)
        m[top:top + ch, left:left + cw] = True
        return m
    if op == "crop_pad":
        keep = params.get("keep", 0.5)
        pos = params.get("position", "random")
        anchor = params.get("anchor", "topleft")
        top, left, ch, cw = _crop_box(h, w, keep, rng, pos)
        y, x = {"orig": (top, left), "topleft": (0, 0), "center": ((h - ch) // 2, (w - cw) // 2)}[anchor]
        m = np.zeros((h, w), dtype=bool)
        m[y:y + ch, x:x + cw] = True
        return m
    if op == "pad":
        b = max(1, round(params.get("frac", 0.05) * h))
        m = np.zeros((h + 2 * b, w + 2 * b), dtype=bool)
        m[b:b + h, b:b + w] = True
        return m
    return np.ones((h, w), dtype=bool)


def _attach_spatial_hooks(detector, extractor, nbits: int, captured: dict):
    """Attach hooks yielding spatial pre-pool logits of shape (1, C, H, W) and deepest GRN activations."""
    hooks = []
    info = {}
    pdec = getattr(extractor, "pixel_decoder", None)
    if pdec is not None and hasattr(pdec, "output_upscaling") and hasattr(pdec, "linear"):
        lin = pdec.linear
        if isinstance(lin, torch.nn.Linear):
            w = lin.weight.detach().float().cpu()[:, :, None, None]
            b = lin.bias.detach().float().cpu() if lin.bias is not None else None
            def _upscale_hook(_m, _in, out):
                feat = out.detach().float().cpu()
                captured["u"] = torch.nn.functional.conv2d(feat, w, b)
            hooks.append(pdec.output_upscaling.register_forward_hook(_upscale_hook))
            info["logit_source"] = "pixel_decoder.output_upscaling+linear"
        elif isinstance(lin, torch.nn.Conv2d):
            hooks.append(lin.register_forward_hook(
                lambda _m, _in, out: captured.__setitem__("u", out.detach().float().cpu())
            ))
            info["logit_source"] = "pixel_decoder.conv_linear"
    else:
        # Fallback for TorchScript models (e.g., WAM ScriptModule exposing pixelwise spatial preds directly).
        info["logit_source"] = "detect_spatial_or_none"

    grn_mods = [mod for mod in extractor.modules() if mod.__class__.__name__ == "GRN"]
    info["n_grn"] = len(grn_mods)
    if grn_mods:
        hooks.append(grn_mods[-1].register_forward_hook(
            lambda _m, _in, out: captured.__setitem__("grn_out", out.detach().float().cpu())
        ))
    return hooks, info


def run_probe(run_root, methods: tuple[str, ...] = ("pixelseal", "videoseal", "wam"),
              limit: int = 50, paths: dict | None = None,
              out_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run mechanistic probe over spatial logits & GRN modules on `limit` watermarked covers."""
    from .methods import build_method

    root = Path(run_root)
    odir = Path(out_dir) if out_dir else (root / "analysis_exp_i")
    odir.mkdir(parents=True, exist_ok=True)
    donors = sorted((root / "data" / "donors").glob("*.png"))
    ctx = AttackContext(cover_dir=root / "data" / "covers", donor_paths=donors)

    rows: list[dict] = []
    arch_info: dict[str, dict] = {}

    for mname in methods:
        method = build_method(mname, paths or {})
        detector = getattr(method.model, "detector", method.model)
        extractor = getattr(detector, "extractor", detector)
        captured: dict[str, torch.Tensor] = {}
        hooks, hinfo = _attach_spatial_hooks(detector, extractor, method.nbits, captured)
        arch_info[mname] = {
            "extractor_cls": extractor.__class__.__name__,
            "img_size": getattr(detector, "img_size", None),
            **hinfo,
        }

        try:
            wm_paths = sorted((root / "wm" / mname).glob("*.png"))[:limit]
            for img_path in wm_paths:
                image_id = img_path.stem
                img = load_rgb(img_path)
                h0, w0 = img.shape[:2]
                msg = message_for(image_id, method.nbits)
                signed_msg = (2.0 * msg.astype(np.float32) - 1.0)  # +1 / -1

                for ch in PROBE_CHAINS:
                    cname = chain_name(ch)
                    att = apply_chain(img, ch, image_id, ctx)
                    kept_full = kept_mask_for_chain(h0, w0, ch, image_id)
                    captured.clear()
                    det = method.detect(att)
                    if "u" not in captured and hasattr(method.model, "detect"):
                        dev = next(method.model.parameters()).device
                        x = to_tensor01(att, dev)
                        with torch.no_grad():
                            raw = method.model.detect(x, is_video=False)
                        preds = raw.get("preds") if isinstance(raw, dict) else None
                        if isinstance(preds, torch.Tensor) and preds.ndim == 4:
                            captured["u"] = preds.detach().float().cpu()
                    sc = _score_row(det, msg)
                    bacc_global = float(sc["bit_acc"]) if sc["bit_acc"] != "" else np.nan
                    score_global = float(sc["score"]) if sc["score"] != "" else np.nan

                    row = {
                        "method": mname, "image_id": image_id, "attack": cname,
                        "kept_frac": float(kept_full.mean()),
                        "bit_acc_global": bacc_global, "score_global": score_global,
                        "bit_acc_kept_pool": np.nan, "bit_acc_core_pool": np.nan,
                        "bit_acc_fill_pool": np.nan,
                        "align_kept": np.nan, "align_core": np.nan,
                        "align_seam": np.nan, "align_fill": np.nan,
                        "det_logit_kept": np.nan, "det_logit_fill": np.nan,
                        "msg_l2_kept": np.nan, "msg_l2_core": np.nan,
                        "msg_l2_seam": np.nan, "msg_l2_fill": np.nan,
                        "grn_l2_kept": np.nan, "grn_l2_fill": np.nan,
                    }

                    if "u" in captured:
                        u = captured["u"][0].numpy()  # (C, Hu, Wu)
                        c_u, hu, wu = u.shape
                        m_res = cv2.resize(kept_full.astype(np.float32), (wu, hu), interpolation=cv2.INTER_AREA)
                        kept_u = m_res >= 0.5
                        core_u = m_res >= 0.95
                        seam_u = (m_res > 0.05) & (m_res < 0.95)
                        fill_u = m_res <= 0.05
                        u_msg = u[1:] if c_u == method.nbits + 1 else u
                        u_det = u[0] if c_u == method.nbits + 1 else None

                        if kept_u.any():
                            pooled_k = u_msg[:, kept_u].mean(axis=1)
                            row["bit_acc_kept_pool"] = float(((pooled_k > 0).astype(np.uint8) == msg).mean())
                            row["align_kept"] = float((signed_msg[:, None] * u_msg[:, kept_u]).mean())
                            row["msg_l2_kept"] = float(np.linalg.norm(u_msg[:, kept_u], axis=0).mean())
                            if u_det is not None:
                                row["det_logit_kept"] = float(u_det[kept_u].mean())
                        if core_u.any():
                            pooled_c = u_msg[:, core_u].mean(axis=1)
                            row["bit_acc_core_pool"] = float(((pooled_c > 0).astype(np.uint8) == msg).mean())
                            row["align_core"] = float((signed_msg[:, None] * u_msg[:, core_u]).mean())
                            row["msg_l2_core"] = float(np.linalg.norm(u_msg[:, core_u], axis=0).mean())
                        if seam_u.any():
                            row["align_seam"] = float((signed_msg[:, None] * u_msg[:, seam_u]).mean())
                            row["msg_l2_seam"] = float(np.linalg.norm(u_msg[:, seam_u], axis=0).mean())
                        if fill_u.any():
                            pooled_f = u_msg[:, fill_u].mean(axis=1)
                            row["bit_acc_fill_pool"] = float(((pooled_f > 0).astype(np.uint8) == msg).mean())
                            row["align_fill"] = float((signed_msg[:, None] * u_msg[:, fill_u]).mean())
                            row["msg_l2_fill"] = float(np.linalg.norm(u_msg[:, fill_u], axis=0).mean())
                            if u_det is not None:
                                row["det_logit_fill"] = float(u_det[fill_u].mean())

                    if "grn_out" in captured:
                        g = captured["grn_out"][0]
                        # ConvNeXtV2 GRN operates in NHWC (H, W, C) inside blocks.
                        if g.ndim == 3:
                            # Infer channel axis cleanly.
                            g_norm = g.norm(dim=-1 if g.shape[-1] > g.shape[0] else 0).numpy()
                            hg, wg = g_norm.shape
                            mg = cv2.resize(kept_full.astype(np.float32), (wg, hg), interpolation=cv2.INTER_AREA)
                            if (mg >= 0.5).any():
                                row["grn_l2_kept"] = float(g_norm[mg >= 0.5].mean())
                            if (mg < 0.5).any():
                                row["grn_l2_fill"] = float(g_norm[mg < 0.5].mean())
                    rows.append(row)
        finally:
            for h in hooks:
                h.remove()
            del method
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(odir / "probe_raw.csv", index=False)
    (odir / "arch_info.json").write_text(json.dumps(arch_info, indent=2), encoding="utf-8")
    summary = (df.groupby(["method", "attack"])
               .mean(numeric_only=True)
               .reset_index())
    summary.to_csv(odir / "probe_summary.csv", index=False)
    return df, summary
