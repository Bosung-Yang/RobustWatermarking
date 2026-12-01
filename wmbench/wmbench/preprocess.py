"""Detector-side input preprocessing policies for Experiment D.

Explores how input normalization before calling ``method.detect(img)`` alters robustness
and false positives under cropping, padding, borders, and shifts:
  - resize:         pass attacked image as-is (detector's built-in resize to native size)
  - pad_tl:         no upscaling when smaller than target; anchor at top-left on canvas
  - pad_center:     no upscaling when smaller than target; center on canvas
  - autotrim:       blindly strip uniform outer rectangular borders (no oracle coords)
  - oracle_realign: invert known transform coordinates back onto original canvas
Add-ons: `run_registration_study` (register to the unwatermarked original, SIFT/ORB) and `run_sync_study`
(blind synchronization with SyncSeal, see wmbench/syncseal.py).
"""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from .attacks import AttackContext, _crop_box, apply_chain, chain_family, chain_name
from .pipeline import _score_row
from .utils import append_csv, load_rgb, message_for, read_csv_keys, stable_seed

PREPROCESS_POLICIES = ("resize", "pad_tl", "pad_center", "autotrim", "oracle_realign")


def pad_to_canvas(img: np.ndarray, anchor: str = "center", target: int = 512, fill: int = 0) -> np.ndarray:
    """Place `img` onto a `target x target` canvas without stretching smaller crops.

    If either side exceeds `target` (e.g. `pad` or `story`), uniformly downscale preserving aspect ratio.
    """
    h, w = img.shape[:2]
    if h == target and w == target:
        return img
    src = img
    if h > target or w > target:
        scale = min(target / h, target / w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        src = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw
    out = np.full((target, target, 3), int(fill), dtype=np.uint8)
    y, x = (0, 0) if anchor == "topleft" else ((target - h) // 2, (target - w) // 2)
    out[y:y + h, x:x + w] = src
    return out


def _uniform_mask_1d(lines: np.ndarray, tol: float, std_max: float) -> np.ndarray:
    """Return boolean mask of axis-0 slices (rows or columns) that are visually flat borders."""
    arr = lines.astype(np.float32)
    med = np.median(arr, axis=1, keepdims=True)
    dev = np.abs(arr - med).max(axis=2)  # max channel deviation per pixel
    q95 = np.percentile(dev, 95, axis=1)
    std = arr.std(axis=1).max(axis=1)
    return (q95 <= tol) & (std <= std_max)


def _strip_edges(mask: np.ndarray, min_strip: int, min_keep: int) -> tuple[int, int]:
    """Find contiguous False/border prefix & suffix lengths exceeding `min_strip`."""
    n = len(mask)
    top = 0
    while top < n and mask[top]:
        top += 1
    bot = n
    while bot > top and mask[bot - 1]:
        bot -= 1
    start = top if top >= min_strip else 0
    end = bot if (n - bot) >= min_strip else n
    if end - start < min_keep:
        return 0, n
    return start, end


def autotrim(img: np.ndarray, tol: float = 4.0, std_max: float = 3.5,
             min_strip: int = 8, min_frac: float = 0.2) -> np.ndarray:
    """Blindly remove uniform solid outer margins (letterboxing, UI chrome top bar, solid padding)."""
    h, w = img.shape[:2]
    t, b = _strip_edges(_uniform_mask_1d(img, tol, std_max), min_strip, max(32, round(min_frac * h)))
    sub = img[t:b]
    # Run column check after stripping top/bottom chrome so top UI bars do not inflate column variance.
    l, r = _strip_edges(_uniform_mask_1d(sub.transpose(1, 0, 2), tol, std_max), min_strip, max(32, round(min_frac * w)))
    trimmed = sub[:, l:r]
    # Second vertical pass in case left/right dark margins masked horizontal edge flatness.
    th, _ = trimmed.shape[:2]
    t2, b2 = _strip_edges(_uniform_mask_1d(trimmed, tol, std_max), min_strip, max(32, round(min_frac * h)))
    out = trimmed[t2:b2]
    return np.ascontiguousarray(out if out.shape[0] >= 32 and out.shape[1] >= 32 else img)


def oracle_realign(img: np.ndarray, chain: list[dict], image_id: str,
                   canvas_hw: tuple[int, int] = (512, 512), fill: int = 0, salt: str = "") -> np.ndarray:
    """Invert known deterministic geometric transform coordinates back onto `canvas_hw`."""
    H0, W0 = canvas_hw
    if not chain:
        return img if img.shape[:2] == (H0, W0) else cv2.resize(img, (W0, H0), interpolation=cv2.INTER_AREA)
    # Only step 0 changes geometry for single ops and `<geom> > jpeg` chains.
    if len(chain) > 2 or (len(chain) == 2 and chain[1]["name"] != "jpeg"):
        return img
    spec = chain[0]
    op = spec["name"]
    params = {k: v for k, v in spec.items() if k != "name"}
    cname = chain_name(chain)
    rng = np.random.default_rng(stable_seed("attack", salt, image_id, cname, 0))
    canvas = np.full((H0, W0, 3), int(fill), dtype=np.uint8)

    if op in ("jpeg", "crop_mask", "patch_insert", "paste_into_host", "identity"):
        return img
    if op in ("crop", "crop_resize"):
        top, left, ch, cw = _crop_box(H0, W0, params.get("keep", 0.5), rng, params.get("position", "random"))
        patch = img if img.shape[:2] == (ch, cw) else cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        canvas[top:top + ch, left:left + cw] = patch
        return canvas
    if op == "crop_pad":
        keep = params.get("keep", 0.5)
        pos = params.get("position", "random")
        anchor = params.get("anchor", "topleft")
        top, left, ch, cw = _crop_box(H0, W0, keep, rng, pos)
        y, x = {"orig": (top, left), "topleft": (0, 0), "center": ((H0 - ch) // 2, (W0 - cw) // 2)}[anchor]
        canvas[top:top + ch, left:left + cw] = img[y:y + ch, x:x + cw]
        return canvas
    if op == "pad":
        b = max(1, round(params.get("frac", 0.05) * H0))
        return np.ascontiguousarray(img[b:b + H0, b:b + W0])
    if op == "story":
        ratio = params.get("ratio", 0.5625)
        H = max(H0, round(W0 / ratio))
        top = (H - H0) // 2
        return np.ascontiguousarray(img[top:top + H0, :W0])
    if op == "screenshot":
        scale = params.get("scale", 0.7)
        bar = round(0.06 * H0)
        sh, sw = max(1, round(H0 * scale)), max(1, round(W0 * scale))
        top = min(H0 - sh, bar + round(0.02 * H0))
        left = (W0 - sw) // 2
        return cv2.resize(img[top:top + sh, left:left + sw], (W0, H0), interpolation=cv2.INTER_LINEAR)
    if op == "collage":
        grid = int(params.get("grid", 2))
        ch, cw = H0 // grid, W0 // grid
        cell = int(rng.integers(grid * grid))
        y, x = (cell // grid) * ch, (cell % grid) * cw
        return cv2.resize(img[y:y + ch, x:x + cw], (W0, H0), interpolation=cv2.INTER_LINEAR)
    if op == "aspect_crop":
        ratio = params.get("ratio", 0.8)
        if W0 / H0 > ratio:
            cw, ch = max(1, round(H0 * ratio)), H0
        else:
            cw, ch = W0, max(1, round(W0 / ratio))
        top, left = (H0 - ch) // 2, (W0 - cw) // 2
        canvas[top:top + ch, left:left + cw] = img if img.shape[:2] == (ch, cw) else cv2.resize(img, (cw, ch))
        return canvas
    if op == "trim":
        px = int(params.get("px", 2))
        side = params.get("side", "left")
        t = px if side in ("top", "all") else 0
        b = (H0 - px) if side in ("bottom", "all") else H0
        l = px if side in ("left", "all") else 0
        r = (W0 - px) if side in ("right", "all") else W0
        canvas[t:b, l:r] = img if img.shape[:2] == (b - t, r - l) else cv2.resize(img, (r - l, b - t))
        return canvas
    if op == "shift":
        dx = int(params.get("dx", 1))
        dy = int(params["dy"]) if params.get("dy") is not None else dx
        if params.get("mode", "fill") == "roll":
            return np.roll(img, (-dy, -dx), axis=(0, 1))
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        return cv2.warpAffine(img, m, (W0, H0), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(int(fill),) * 3)
    if op == "zoom":
        z = float(params.get("z", 1.1))
        ch, cw = max(1, round(H0 / z)), max(1, round(W0 / z))
        top, left = (H0 - ch) // 2, (W0 - cw) // 2
        canvas[top:top + ch, left:left + cw] = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        return canvas
    return img


def oracle_affine(chain: list[dict], image_id: str, query_hw: tuple[int, int],
                  canvas_hw: tuple[int, int] = (512, 512), salt: str = "", seed_name: str | None = None):
    """Ground truth for the chains `oracle_realign` inverts: the 2x3 affine that maps query pixel
    coordinates (x, y; pixel centres at integers, OpenCV convention) onto the original canvas, and the
    box (x0, y0, x1, y1) of the query that holds original content. None for other chains.
    Used only to score how far a registration lands from the true position."""
    H0, W0 = canvas_hw
    hq, wq = query_hw

    def tr(tx, ty, sx=1.0, sy=None):
        sy = sx if sy is None else sy
        return np.float64([[sx, 0.0, tx], [0.0, sy, ty]])

    if not chain:
        return tr(0, 0), (0, 0, wq, hq)
    if len(chain) >= 2 and chain[1]["name"] == "resize" and all(s["name"] == "jpeg" for s in chain[2:]):
        # <geom> > resize(scale) [> jpeg]: undo the INTER_AREA rescale, then the first step
        s = float(chain[1].get("scale", 0.5))
        inner = oracle_affine(chain[:1], image_id, (round(hq / s), round(wq / s)), canvas_hw, salt,
                              seed_name=chain_name(chain))
        if inner is None:
            return None
        M1, (x0, y0, x1, y1) = inner
        up = np.float64([[1 / s, 0, 0.5 / s - 0.5], [0, 1 / s, 0.5 / s - 0.5], [0, 0, 1]])
        M = np.vstack([M1, [0, 0, 1]]) @ up
        return M[:2], (x0 * s, y0 * s, x1 * s, y1 * s)
    if len(chain) > 2 or (len(chain) == 2 and chain[1]["name"] != "jpeg"):
        return None
    spec = chain[0]
    op = spec["name"]
    params = {k: v for k, v in spec.items() if k != "name"}
    rng = np.random.default_rng(stable_seed("attack", salt, image_id, seed_name or chain_name(chain), 0))
    if op in ("identity", "jpeg"):
        return tr(0, 0), (0, 0, wq, hq)
    if op == "crop":
        top, left, ch, cw = _crop_box(H0, W0, params.get("keep", 0.5), rng, params.get("position", "random"))
        return tr(left, top), (0, 0, cw, ch)
    if op == "crop_pad":
        top, left, ch, cw = _crop_box(H0, W0, params.get("keep", 0.5), rng, params.get("position", "random"))
        y, x = {"orig": (top, left), "topleft": (0, 0),
                "center": ((H0 - ch) // 2, (W0 - cw) // 2)}[params.get("anchor", "topleft")]
        return tr(left - x, top - y), (x, y, x + cw, y + ch)
    if op == "pad":
        b = max(1, round(params.get("frac", 0.05) * H0))
        return tr(-b, -b), (b, b, b + W0, b + H0)
    if op == "story":
        H = max(H0, round(W0 / params.get("ratio", 0.5625)))
        top = (H - H0) // 2
        return tr(0, -top), (0, top, W0, top + H0)
    if op == "screenshot":
        scale = params.get("scale", 0.7)
        bar = round(0.06 * H0)
        sh, sw = max(1, round(H0 * scale)), max(1, round(W0 * scale))
        top = min(H0 - sh, bar + round(0.02 * H0))
        left = (W0 - sw) // 2
        sx, sy = W0 / sw, H0 / sh  # inverse of the INTER_AREA downscale
        return tr((0.5 - left) * sx - 0.5, (0.5 - top) * sy - 0.5, sx, sy), (left, top, left + sw, top + sh)
    if op == "aspect_crop":
        ratio = params.get("ratio", 0.8)
        cw, ch = (max(1, round(H0 * ratio)), H0) if W0 / H0 > ratio else (W0, max(1, round(W0 / ratio)))
        top, left = (H0 - ch) // 2, (W0 - cw) // 2
        return tr(left, top), (0, 0, cw, ch)
    if op == "trim":
        px, side = int(params.get("px", 2)), params.get("side", "left")
        t = px if side in ("top", "all") else 0
        l = px if side in ("left", "all") else 0
        return tr(l, t), (0, 0, wq, hq)
    if op == "shift":
        dx = int(params.get("dx", 1))
        dy = int(params["dy"]) if params.get("dy") is not None else dx
        box = (0, 0, wq, hq) if params.get("mode", "fill") == "roll" else (max(dx, 0), max(dy, 0), wq, hq)
        return tr(-dx, -dy), box
    if op == "zoom":
        z = float(params.get("z", 1.1))
        ch, cw = max(1, round(H0 / z)), max(1, round(W0 / z))
        top, left = (H0 - ch) // 2, (W0 - cw) // 2
        sx, sy = cw / W0, ch / H0  # inverse of the INTER_LINEAR upscale
        return tr(left + 0.5 * sx - 0.5, top + 0.5 * sy - 0.5, sx, sy), (0, 0, wq, hq)
    return None


def ref_features(ref: np.ndarray, kind: str = "sift"):
    """Keypoints and descriptors of the unwatermarked original used as the registration reference."""
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    det = cv2.SIFT_create() if kind == "sift" else cv2.ORB_create(nfeatures=5000)
    return det.detectAndCompute(gray, None)


def register_to_reference(img: np.ndarray, ref_feats, kind: str = "sift", canvas_hw: tuple[int, int] = (512, 512),
                          fill: int = 0, ratio: float = 0.75, ransac_thr: float = 3.0,
                          min_inliers: int = 10) -> tuple[np.ndarray, dict]:
    """Non-blind registration: match keypoints of `img` against its unwatermarked original (Lowe ratio test),
    fit a similarity transform (rotation, uniform scale, translation) with RANSAC and least-squares
    refinement, and warp `img` onto the original canvas (bilinear, `fill` outside).
    When the fit fails, `img` is returned unchanged, i.e. the verifier falls back to the blind input."""
    info = {"ok": False, "n_kp": 0, "n_good": 0, "n_inl": 0, "M": None}
    kr, dr = ref_feats
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    det = cv2.SIFT_create() if kind == "sift" else cv2.ORB_create(nfeatures=5000)
    kq, dq = det.detectAndCompute(gray, None)
    info["n_kp"] = len(kq)
    if dq is None or dr is None or len(kq) < 2 or len(kr) < 2:
        return img, info
    norm = cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(dq, dr, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    info["n_good"] = len(good)
    if len(good) < min_inliers:
        return img, info
    src = np.float32([kq[m.queryIdx].pt for m in good])
    dst = np.float32([kr[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thr,
                                         maxIters=5000, confidence=0.999, refineIters=10)
    info["n_inl"] = int(inl.sum()) if inl is not None else 0
    if M is None or info["n_inl"] < min_inliers:
        return img, info
    H0, W0 = canvas_hw
    out = cv2.warpAffine(img, M, (W0, H0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(int(fill),) * 3)
    info.update(ok=True, M=M)
    return out, info


def registration_error(M_est: np.ndarray, truth, n: int = 5) -> dict:
    """Distance (canvas px) between where the estimate and the truth put an n x n grid over the content box,
    plus the scale error of the estimate."""
    M_true, (x0, y0, x1, y1) = truth
    xs, ys = np.linspace(x0, x1 - 1, n), np.linspace(y0, y1 - 1, n)
    P = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    err = np.linalg.norm(Ph @ M_est.T - Ph @ M_true.T, axis=1)
    c = np.array([[(x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2, 1.0]])
    s_est = float(np.sqrt(abs(np.linalg.det(M_est[:, :2]))))
    s_true = float(np.sqrt(abs(np.linalg.det(M_true[:, :2]))))
    return {"err_mean": float(err.mean()), "err_max": float(err.max()),
            "err_center": float(np.linalg.norm(c @ M_est.T - c @ M_true.T)),
            "scale_err": s_est / s_true - 1.0,
            "rot_deg": float(np.degrees(np.arctan2(M_est[1, 0], M_est[0, 0])))}


def apply_preprocess(img: np.ndarray, policy: str, chain: list[dict] | None = None,
                     image_id: str = "", target: int = 512, fill: int = 0, ref_feats=None) -> np.ndarray:
    """Dispatch detector preprocessing policy before ``method.detect``.
    `register_sift` / `register_orb` need `ref_feats` (see `ref_features`) of the unwatermarked original."""
    if policy == "resize":
        return img
    if policy == "pad_tl":
        return pad_to_canvas(img, anchor="topleft", target=target, fill=fill)
    if policy == "pad_center":
        return pad_to_canvas(img, anchor="center", target=target, fill=fill)
    if policy == "autotrim":
        return autotrim(img)
    if policy == "oracle_realign":
        return oracle_realign(img, chain or [], image_id=image_id, canvas_hw=(target, target), fill=fill)
    if policy in ("register_sift", "register_orb"):
        return register_to_reference(img, ref_feats, kind=policy.split("_", 1)[1], canvas_hw=(target, target),
                                     fill=fill)[0]
    raise ValueError(f"Unknown preprocessing policy {policy!r}")


# Focused representative suite for Experiment D across all geometric & border families.
PREPROCESS_CHAINS: list[list[dict]] = [
    [],
    [{"name": "shift", "dx": 4}],
    [{"name": "shift", "dx": 16}],
    [{"name": "zoom", "z": 1.05}],
    [{"name": "zoom", "z": 1.2}],
    [{"name": "crop", "keep": 0.9, "position": "random"}],
    [{"name": "crop", "keep": 0.75, "position": "random"}],
    [{"name": "crop", "keep": 0.5, "position": "random"}],
    [{"name": "crop", "keep": 0.5, "position": "center"}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "center", "fill": 0}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "topleft", "fill": 0}],
    [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "center", "fill": 255}],
    [{"name": "pad", "frac": 0.05, "fill": 255}],
    [{"name": "pad", "frac": 0.2, "fill": 0}],
    [{"name": "pad", "frac": 0.2, "fill": 255}],
    [{"name": "pad", "frac": 0.2, "fill": "blur"}],
    [{"name": "trim", "px": 8, "side": "left"}],
    [{"name": "trim", "px": 32, "side": "left"}],
    [{"name": "aspect_crop", "ratio": 0.8}],
    [{"name": "aspect_crop", "ratio": 0.5625}],
    [{"name": "story", "fill": 0}],
    [{"name": "story", "fill": 255}],
    [{"name": "story", "fill": 255}, {"name": "jpeg", "q": 80}],
    [{"name": "story", "fill": "blur"}],
    [{"name": "screenshot", "scale": 0.8}],
]

def _safe_score(method, img, msg) -> dict:
    """Detect and score; a detector that cannot read the input (e.g. DWT-DCT below 256x256 pixels) counts as
    not detected with bit accuracy 0.5, as in the main benchmark."""
    try:
        return _score_row(method.detect(img), msg)
    except RuntimeError:
        return {"bit_acc": 0.5 if msg is not None else "", "score": ""}


FIELDS = ["method", "policy", "image_id", "is_wm", "attack", "family", "bit_acc", "score", "ms"]


def run_preprocess_study(method, run_root, chains: list[list[dict]] | None = None,
                         policies: tuple[str, ...] = PREPROCESS_POLICIES,
                         limit: int | None = 150, neg_limit: int = 150,
                         out_subdir: str = "results_preprocess",
                         flush_every: int = 50) -> Path:
    """Evaluate `(method, policy)` across watermarked and unwatermarked images, resumable."""
    root = Path(run_root)
    chains = PREPROCESS_CHAINS if chains is None else chains
    out_path = root / out_subdir / f"{method.name}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_csv_keys(out_path, ["policy", "image_id", "is_wm", "attack"])

    wm_dir = root / "wm" / method.name
    covers = sorted((root / "data" / "covers").glob("*.png"))
    donors = sorted((root / "data" / "donors").glob("*.png"))
    wm_paths = sorted(wm_dir.glob("*.png"))[:limit]
    neg_paths = covers[:neg_limit]

    ctx = AttackContext(cover_dir=root / "data" / "covers", donor_paths=donors)
    items = [(p, 1) for p in wm_paths] + [(p, 0) for p in neg_paths]
    buf: list[dict] = []

    for img_path, is_wm in items:
        image_id = img_path.stem
        img = load_rgb(img_path)
        msg = message_for(image_id, method.nbits) if method.nbits else None
        for ch in chains:
            cname = chain_name(ch)
            fam = chain_family(ch)
            if all((pol, image_id, str(is_wm), cname) in done for pol in policies):
                continue
            att = apply_chain(img, ch, image_id, ctx)
            for pol in policies:
                if (pol, image_id, str(is_wm), cname) in done:
                    continue
                proc = apply_preprocess(att, pol, ch, image_id=image_id)
                t0 = time.perf_counter()
                sc = _safe_score(method, proc, msg)
                ms = (time.perf_counter() - t0) * 1000.0
                buf.append({
                    "method": method.name, "policy": pol, "image_id": image_id,
                    "is_wm": is_wm, "attack": cname, "family": fam,
                    "bit_acc": sc["bit_acc"], "score": sc["score"], "ms": round(ms, 2),
                })
        if len(buf) >= flush_every * len(policies):
            append_csv(out_path, buf, FIELDS)
            buf.clear()
    if buf:
        append_csv(out_path, buf, FIELDS)
    return out_path


REG_LOG_FIELDS = ["method", "policy", "image_id", "is_wm", "attack", "ok", "n_kp", "n_good", "n_inl",
                  "err_mean", "err_max", "err_center", "scale_err", "rot_deg", "reg_ms"]


def run_registration_study(method, run_root, chains: list[list[dict]] | None = None, kind: str = "sift",
                           limit: int | None = 150, neg_limit: int = 150,
                           out_subdir: str = "results_preprocess_reg", flush_every: int = 20) -> Path:
    """Exp D add-on: the same chains and images as `run_preprocess_study`, but each attacked image is first
    registered to its unwatermarked original (`register_to_reference`), as a verifier holding the original
    would do. Scores go to `<method>.csv` (same columns, policy `register_<kind>`); per-query registration
    statistics and the error against `oracle_affine` go to `<method>_reglog.csv`. Resumable."""
    root = Path(run_root)
    chains = PREPROCESS_CHAINS if chains is None else chains
    pol = f"register_{kind}"
    out_path = root / out_subdir / f"{method.name}.csv"
    log_path = root / out_subdir / f"{method.name}_reglog.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_csv_keys(out_path, ["policy", "image_id", "is_wm", "attack"])

    cover_dir = root / "data" / "covers"
    covers = sorted(cover_dir.glob("*.png"))
    donors = sorted((root / "data" / "donors").glob("*.png"))
    wm_paths = sorted((root / "wm" / method.name).glob("*.png"))[:limit]
    items = [(p, 1) for p in wm_paths] + [(p, 0) for p in covers[:neg_limit]]
    ctx = AttackContext(cover_dir=cover_dir, donor_paths=donors)
    feats: dict[str, tuple] = {}
    buf: list[dict] = []
    log: list[dict] = []

    for img_path, is_wm in items:
        image_id = img_path.stem
        todo = [ch for ch in chains if (pol, image_id, str(is_wm), chain_name(ch)) not in done]
        if not todo:
            continue
        if image_id not in feats:
            feats[image_id] = ref_features(load_rgb(cover_dir / f"{image_id}.png"), kind)
        img = load_rgb(img_path)
        msg = message_for(image_id, method.nbits) if method.nbits else None
        for ch in todo:
            cname = chain_name(ch)
            att = apply_chain(img, ch, image_id, ctx)
            t0 = time.perf_counter()
            proc, info = register_to_reference(att, feats[image_id], kind=kind)
            reg_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            sc = _safe_score(method, proc, msg)
            ms = (time.perf_counter() - t0) * 1000.0
            buf.append({"method": method.name, "policy": pol, "image_id": image_id, "is_wm": is_wm,
                        "attack": cname, "family": chain_family(ch), "bit_acc": sc["bit_acc"],
                        "score": sc["score"], "ms": round(ms, 2)})
            truth = oracle_affine(ch, image_id, att.shape[:2])
            err = registration_error(info["M"], truth) if (info["ok"] and truth is not None) else {}
            log.append({"method": method.name, "policy": pol, "image_id": image_id, "is_wm": is_wm,
                        "attack": cname, "ok": int(info["ok"]), "n_kp": info["n_kp"], "n_good": info["n_good"],
                        "n_inl": info["n_inl"], **{k: err.get(k, "") for k in REG_LOG_FIELDS[9:14]},
                        "reg_ms": round(reg_ms, 1)})
        if len(buf) >= flush_every * len(chains):
            append_csv(out_path, buf, FIELDS)
            append_csv(log_path, log, REG_LOG_FIELDS)
            buf.clear()
            log.clear()
    if buf:
        append_csv(out_path, buf, FIELDS)
        append_csv(log_path, log, REG_LOG_FIELDS)
    return out_path


SYNC_POLICIES_WM = ("sync_none", "sync_unwarp", "sync_fine", "sync_oracle")
SYNC_POLICIES_NEG = ("sync_unwarp", "sync_fine")
SYNC_LOG_FIELDS = ["method", "image_id", "is_wm", "attack", "pts", "err_mean", "err_max", "err_center", "sync_ms"]
SYNC_QUALITY_FIELDS = ["method", "image_id", "psnr_vs_wm", "psnr_vs_cover", "embed_ms"]


def run_sync_study(method, run_root, sync, chains: list[list[dict]] | None = None, limit: int | None = 150,
                   neg_limit: int = 150, out_subdir: str = "results_preprocess_sync", cache_subdir: str = "wm_sync",
                   on_image=None) -> Path:
    """Exp D add-on: blind synchronization (SyncSeal, `wmbench.syncseal.SyncSeal`) in front of the decoder.

    The same chains and images as `run_preprocess_study`. Watermarked images get the synchronization watermark
    on top of their own (as in the SyncSeal paper; cached as <cache_subdir>/<method>/<id>.png), then each chain.
    Negatives are the clean covers, with neither watermark, i.e. images that never went through the system.
    Policies (column `policy` of <method>.csv, same columns as Exp D):
      sync_none    decode the attacked image as is (effect of the added signal alone; compare Exp D resize)
      sync_unwarp  SyncSeal's corner prediction + its released unwarp
      sync_fine    the same prediction, one bilinear warp of the attacked image, no rounding
      sync_oracle  the true position (oracle_realign), i.e. the ceiling with the added signal present
    Negatives get sync_unwarp and sync_fine only (their sync_none / sync_oracle are Exp D's resize /
    oracle_realign rows). <method>_synclog.csv holds the predicted corners and their error against
    `oracle_affine`; <method>_quality.csv the PSNR cost of the added signal. `on_image()` runs before every
    image (the GCP runner passes its budget/stop gate). Resumable per image."""
    from .syncseal import homography_error
    from .utils import psnr, save_png

    root = Path(run_root)
    chains = PREPROCESS_CHAINS if chains is None else chains
    out_dir = root / out_subdir
    out_path = out_dir / f"{method.name}.csv"
    log_path = out_dir / f"{method.name}_synclog.csv"
    q_path = out_dir / f"{method.name}_quality.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = read_csv_keys(out_path, ["policy", "image_id", "is_wm", "attack"])
    logged = read_csv_keys(log_path, ["image_id", "is_wm", "attack"])
    q_done = {k[0] for k in read_csv_keys(q_path, ["image_id"])}

    cover_dir = root / "data" / "covers"
    covers = sorted(cover_dir.glob("*.png"))
    wm_paths = sorted((root / "wm" / method.name).glob("*.png"))[:limit]
    items = [(p, 1) for p in wm_paths] + [(p, 0) for p in covers[:neg_limit]]
    ctx = AttackContext(cover_dir=cover_dir, donor_paths=sorted((root / "data" / "donors").glob("*.png")))
    cache = root / cache_subdir / method.name

    for img_path, is_wm in items:
        image_id = img_path.stem
        pols = SYNC_POLICIES_WM if is_wm else SYNC_POLICIES_NEG
        todo = [ch for ch in chains if any((p, image_id, str(is_wm), chain_name(ch)) not in done for p in pols)]
        if not todo:
            continue
        if on_image is not None:
            on_image()
        img = load_rgb(img_path)
        if is_wm:
            cpath = cache / f"{image_id}.png"
            if cpath.exists():
                src = load_rgb(cpath)
            else:
                t0 = time.perf_counter()
                src = sync.embed(img)
                embed_ms = (time.perf_counter() - t0) * 1000.0
                save_png(src, cpath)
                if image_id not in q_done:
                    append_csv(q_path, [{"method": method.name, "image_id": image_id,
                                         "psnr_vs_wm": round(psnr(src, img), 3),
                                         "psnr_vs_cover": round(psnr(src, load_rgb(cover_dir / f"{image_id}.png")), 3),
                                         "embed_ms": round(embed_ms, 1)}], SYNC_QUALITY_FIELDS)
                    q_done.add(image_id)
        else:
            src = img
        msg = message_for(image_id, method.nbits) if method.nbits else None
        rows, logs = [], []
        for ch in todo:
            cname = chain_name(ch)
            att = apply_chain(src, ch, image_id, ctx)
            t0 = time.perf_counter()
            pts = sync.detect(att)
            sync_ms = (time.perf_counter() - t0) * 1000.0
            fine, Hm = sync.unwarp_fine(att, pts)
            make = {"sync_none": lambda: att, "sync_unwarp": lambda: sync.unwarp(att, pts),
                    "sync_fine": lambda: fine, "sync_oracle": lambda: oracle_realign(att, ch, image_id=image_id)}
            for pol in pols:
                if (pol, image_id, str(is_wm), cname) in done:
                    continue
                proc = make[pol]()
                t0 = time.perf_counter()
                sc = _safe_score(method, proc, msg)
                ms = (time.perf_counter() - t0) * 1000.0
                rows.append({"method": method.name, "policy": pol, "image_id": image_id, "is_wm": is_wm,
                             "attack": cname, "family": chain_family(ch), "bit_acc": sc["bit_acc"],
                             "score": sc["score"], "ms": round(ms, 2)})
            if (image_id, str(is_wm), cname) in logged:
                continue
            truth = oracle_affine(ch, image_id, att.shape[:2])
            err = homography_error(Hm, truth) if truth is not None else {}
            logs.append({"method": method.name, "image_id": image_id, "is_wm": is_wm, "attack": cname,
                         "pts": " ".join(f"{v:.4f}" for v in pts), **{k: round(v, 3) for k, v in err.items()},
                         "sync_ms": round(sync_ms, 1)})
        append_csv(out_path, rows, FIELDS)  # a kill in between loses this image's log rows, never duplicates
        append_csv(log_path, logs, SYNC_LOG_FIELDS)
        done.update((r["policy"], image_id, str(is_wm), r["attack"]) for r in rows)
        logged.update((image_id, str(is_wm), r["attack"]) for r in logs)
    return out_path
