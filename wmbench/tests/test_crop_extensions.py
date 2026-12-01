"""Unit tests for Stage 3 crop extensions, preprocessing realignment, and Experiment I masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wmbench.attacks import apply_chain
from wmbench.crop_analysis import thresholds as crop_thresholds
from wmbench.crop_extensions import predict_composite, pvalue_calibration, summarize_preprocess
from wmbench.exp_i_pixelseal import kept_mask_for_chain
from wmbench.methods.base import Detection, WatermarkMethod
from wmbench.pipeline import detect_pool
from wmbench.preprocess import apply_preprocess, autotrim, oracle_realign, pad_to_canvas, run_preprocess_study


def _coord_grid(h: int = 512, w: int = 512) -> np.ndarray:
    """RGB image encoding normalized spatial coordinates for exact geometry tests."""
    ys = np.linspace(20, 235, h, dtype=np.float32)[:, None]
    xs = np.linspace(20, 235, w, dtype=np.float32)[None, :]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = np.broadcast_to(np.round(ys), (h, w)).astype(np.uint8)
    img[..., 1] = np.broadcast_to(np.round(xs), (h, w)).astype(np.uint8)
    img[..., 2] = 128
    return img


def test_pad_to_canvas_preserves_size_and_content():
    small = np.full((100, 120, 3), 200, dtype=np.uint8)
    tl = pad_to_canvas(small, anchor="topleft", target=512, fill=0)
    ctr = pad_to_canvas(small, anchor="center", target=512, fill=0)
    assert tl.shape == (512, 512, 3) and ctr.shape == (512, 512, 3)
    assert (tl[:100, :120] == 200).all() and (tl[100:, :] == 0).all()
    assert (ctr[206:306, 196:316] == 200).all()

    large = np.full((910, 512, 3), 150, dtype=np.uint8)
    fit = pad_to_canvas(large, anchor="center", target=512, fill=0)
    assert fit.shape == (512, 512, 3)


def test_autotrim_strips_solid_borders_without_touching_texture():
    rng = np.random.default_rng(7)
    tex = rng.integers(10, 245, size=(512, 512, 3), dtype=np.uint8)
    assert autotrim(tex).shape == (512, 512, 3)

    for ch in (
        [{"name": "pad", "frac": 0.2, "fill": 255}],
        [{"name": "pad", "frac": 0.2, "fill": 0}],
        [{"name": "story", "fill": 255}],
        [{"name": "story", "fill": 0}],
        [{"name": "screenshot", "scale": 0.8}],
        [{"name": "story", "fill": 255}, {"name": "jpeg", "q": 80}],
    ):
        att = apply_chain(tex, ch, "img001")
        out = autotrim(att)
        # Recovered interior stays well below bordered aspect distortion and near content.
        assert out.shape[0] <= att.shape[0] and out.shape[1] <= att.shape[1]
        if ch[0]["name"] in ("pad", "story"):
            tol_px = 20 if len(ch) > 1 else 4
            assert abs(out.shape[0] - 512) <= tol_px and abs(out.shape[1] - 512) <= tol_px
        else:
            assert out.shape[0] < 450 and out.shape[1] < 450


def test_oracle_realign_matches_kept_mask_and_coordinates():
    grid = _coord_grid(512, 512)
    chains = [
        [{"name": "crop", "keep": 0.5, "position": "random"}],
        [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "center", "fill": 0}],
        [{"name": "crop_pad", "keep": 0.5, "position": "random", "anchor": "topleft", "fill": 255}],
        [{"name": "pad", "frac": 0.2, "fill": 0}],
        [{"name": "story", "fill": 255}],
        [{"name": "trim", "px": 16, "side": "left"}],
        [{"name": "aspect_crop", "ratio": 0.8}],
        [{"name": "shift", "dx": 12, "mode": "fill"}],
    ]
    for ch in chains:
        att = apply_chain(grid, ch, "000000000285")
        rec = oracle_realign(att, ch, image_id="000000000285", canvas_hw=(512, 512), fill=0)
        assert rec.shape == (512, 512, 3)
        # Surviving blue marker 128 indicates realigned content pixels must exactly match grid!
        alive = rec[..., 2] == 128
        assert alive.any()
        assert np.array_equal(rec[alive], grid[alive]), f"mismatch for {ch}"

    km = kept_mask_for_chain(512, 512, [{"name": "pad", "frac": 0.2, "fill": 0}], "000000000285")
    assert km.sum() == 512 * 512 and abs(km.mean() - 1.0 / 1.4 ** 2) < 0.02
    assert apply_preprocess(grid, "resize").shape == (512, 512, 3)


def test_predict_composite_and_pvalue_calibration(tmp_path):
    # Synthetic deterministic dataset validating Experiment B & F computations.
    rng = np.random.default_rng(123)
    rc_dir = tmp_path / "results_crop"
    rc_dir.mkdir(parents=True)
    rows = []
    # 200 clean negatives drawn with 30-bit Bernoulli(0.5)
    for i in range(200):
        k = int(rng.binomial(30, 0.5))
        rows.append({
            "method": "cin", "image_id": f"neg{i:04d}", "is_wm": 0, "attack": "identity",
            "family": "identity", "n_ops": 0, "bit_acc": k / 30.0, "soft_corr": (k / 15.0) - 1.0,
            "score": (k / 15.0) - 1.0, "bits_correct": "1" * k + "0" * (30 - k),
            "height": 512, "width": 512, "ms": 1.0, "error": "",
        })
    # Positive attacks: identity, shift(dx=1..64), crop(center & random), crop_mask, crop_pad
    atts = [
        ("identity", "identity", 1.0),
        ("shift(dx=8)", "shift", 1.0),
        ("shift(dx=2,mode=roll)", "shift", 1.0),
        ("shift(dx=64)", "shift", 0.5),
        ("crop(keep=0.5,position=center)", "crop", 0.9),
        ("crop(keep=0.5,position=random)", "crop", 0.7),
        ("crop_mask(fill=0,keep=0.5,position=random)", "crop_mask", 0.95),
        ("crop_pad(anchor=center,fill=0,keep=0.5,position=random)", "crop_pad", 0.8),
    ]
    for i in range(40):
        for att, fam, sc in atts:
            rows.append({
                "method": "cin", "image_id": f"wm{i:04d}", "is_wm": 1, "attack": att,
                "family": fam, "n_ops": 1, "bit_acc": 0.5 + 0.5 * sc, "soft_corr": sc,
                "score": sc, "bits_correct": "1" * 30, "height": 512, "width": 512,
                "ms": 1.0, "error": "",
            })
    pd.DataFrame(rows).to_csv(rc_dir / "cin.csv", index=False)

    pred, mae = predict_composite(tmp_path, fpr=0.05)
    assert len(pred) >= 2 and set(mae.group) >= {"crop_random", "crop_pad"}
    cal, _ = pvalue_calibration(tmp_path, alphas=(0.05, 0.01))
    assert len(cal) == 2 and cal.n_neg.iloc[0] == 200

    pp_dir = tmp_path / "results_preprocess"
    pp_dir.mkdir(parents=True)
    pd.DataFrame([
        {"method": "cin", "policy": "resize", "image_id": "a", "is_wm": 0, "attack": "identity",
         "family": "identity", "bit_acc": 0.5, "score": 0.0, "ms": 1.0},
        {"method": "cin", "policy": "resize", "image_id": "w", "is_wm": 1, "attack": "story(fill=255)",
         "family": "story", "bit_acc": 0.9, "score": 0.8, "ms": 1.0},
    ]).to_csv(pp_dir / "cin.csv", index=False)
    ps = summarize_preprocess(tmp_path)
    assert len(ps) == 1 and ps.tpr_policy_thr.iloc[0] == 1.0


class _DummyPosthoc(WatermarkMethod):
    name = "dummy_mb"
    kind = "posthoc"
    nbits = 48

    def embed(self, img, msg):
        return img

    def detect(self, img):
        bits = (img[:48, 0, 0] > 127).astype(np.uint8)
        soft = np.where(bits > 0, 1.0, -1.0)
        return Detection(bits=bits, soft=soft, score=None)


def test_detect_pool_and_discrete_thresholds(tmp_path):
    from wmbench.utils import save_png

    coco = tmp_path / "coco"
    donors = tmp_path / "data" / "donors"
    covers = tmp_path / "data" / "covers"
    wm_dir = tmp_path / "wm" / "dummy_mb"
    for d in (coco, donors, covers, wm_dir):
        d.mkdir(parents=True)
    rng = np.random.default_rng(5)
    for i in range(6):
        im = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
        save_png(im, coco / f"{900 + i:012d}.png")
    for i in range(3):
        im = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
        save_png(im, covers / f"{i:012d}.png")
        save_png(im, wm_dir / f"{i:012d}.png")
        save_png(im, donors / f"d{i}.png")

    m = _DummyPosthoc()
    out_pool = detect_pool(m, tmp_path, coco, [[]], n=6, size=512, min_side=384)
    pdf = pd.read_csv(out_pool)
    assert len(pdf) == 6 and pdf["score"].notna().all() and pdf["bit_acc"].notna().all()

    rc = tmp_path / "results_crop" / "dummy_mb.csv"
    rc.parent.mkdir(parents=True)
    pd.DataFrame([
        {"method": "dummy_mb", "image_id": f"{i:012d}", "is_wm": 0, "attack": "identity",
         "family": "identity", "n_ops": 0, "bit_acc": 0.5, "soft_corr": 0.0,
         "score": 0.5 + 0.02 * (i % 5), "bits_correct": "1" * 24 + "0" * 24,
         "height": 512, "width": 512, "ms": 1.0, "error": ""}
        for i in range(200)
    ]).to_csv(rc, index=False)
    thr = crop_thresholds(tmp_path, ["dummy_mb"], fprs=(0.01,))
    assert thr.n_neg.iloc[0] == 206 and thr.n_pool.iloc[0] == 6

    out_pp = run_preprocess_study(m, tmp_path, chains=[[]], policies=("resize", "autotrim"), limit=2, neg_limit=2)
    ppdf = pd.read_csv(out_pp)
    assert len(ppdf) == 8 and ppdf["score"].notna().all()


def test_tolerance_skips_nans_and_exact_boundary():
    from wmbench.crop_analysis import add_normalized_tolerances, rank_correlations, tolerance

    df = pd.DataFrame(
        {"gs": [1.0, 1.0, np.nan, 0.057, 0.027], "edge": [1.0, 0.500, np.nan, 0.1, 0.0], "cin": [1.0, 1.0, np.nan, 0.514, 0.0],
         "lite_one": [0.9, np.nan, np.nan, np.nan, np.nan]},
        index=[0.0, 2.0, 6.0, 8.0, 16.0],
    )
    t = tolerance(df, level=0.5, decreasing_with="up")
    expected_gs = 2.0 + (1.0 - 0.5) / (1.0 - 0.057) * 6.0
    assert abs(t["gs"] - expected_gs) < 1e-6
    assert abs(t["edge"] - 2.0) < 1e-6
    t2 = tolerance(df, level=0.5, decreasing_with="up", min_points=2)
    assert np.isnan(t2["lite_one"]) and np.isfinite(t2["gs"])
    nt = add_normalized_tolerances(pd.DataFrame({"T50_px": t}))
    assert nt.loc["cin", "R_d"] == 128 and abs(nt.loc["cin", "T50_det_px"] - nt.loc["cin", "T50_px"] * 0.25) < 1e-6

    atts = [
        ("crop_mask", "crop_mask(keep=0.5,position=random)"),
        ("crop", "crop(keep=0.5,position=random)"),
        ("crop", "crop(keep=0.5,position=center)"),
        ("aspect_crop", "aspect_crop(ratio=0.8)"),
        ("pad", "pad(fill=255,frac=0.1)"),
        ("shift", "shift(dx=8)"),
        ("zoom", "zoom(z=1.5)"),
    ]
    rows = []
    for idx, m in enumerate(("m1", "m2", "m3", "m4")):
        for rep in range(15):
            for fam, att in atts:
                rows.append({"method": m, "family": fam, "attack": att, "tpr@0.01": 0.1 * (idx + 1) + 0.001 * rep})
    rc = rank_correlations(pd.DataFrame(rows), exclude_methods=("m4",))
    assert (rc["n_methods"] == 3).all()


def _textured(h: int = 512, w: int = 512, seed: int = 7) -> np.ndarray:
    """Deterministic photo-like texture (blurred noise at two scales) so SIFT finds keypoints."""
    import cv2

    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.integers(0, 256, (h // 16, w // 16, 3), dtype=np.uint8), (w, h),
                        interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fine = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (0, 0), 1.5).astype(np.float32)
    return np.clip(0.6 * coarse + 0.4 * fine, 0, 255).astype(np.uint8)


def test_registration_recovers_oracle_geometry():
    from wmbench.preprocess import oracle_affine, ref_features, register_to_reference, registration_error

    img = _textured()
    feats = ref_features(img)
    chains = [
        [{"name": "crop", "keep": 0.5, "position": "random"}],
        [{"name": "pad", "frac": 0.2, "fill": 255}],
        [{"name": "zoom", "z": 1.2}],
        [{"name": "screenshot", "scale": 0.8}],
        [{"name": "story", "fill": 0}],
        [{"name": "shift", "dx": 4}],
    ]
    for ch in chains:
        att = apply_chain(img, ch, "000000000285")
        out, info = register_to_reference(att, feats)
        assert info["ok"] and out.shape == (512, 512, 3), ch
        err = registration_error(info["M"], oracle_affine(ch, "000000000285", att.shape[:2]))
        assert err["err_max"] < 0.3 and abs(err["scale_err"]) < 1e-3, (ch, err)
        orc = oracle_realign(att, ch, image_id="000000000285", canvas_hw=(512, 512), fill=0)
        assert np.abs(out.astype(float) - orc.astype(float)).mean() < 2.0, ch
    # unrelated query: registration must fail and fall back to the input unchanged
    other = _textured(seed=99)[:300, :300]
    out, info = register_to_reference(other, feats)
    assert not info["ok"] and out is other
