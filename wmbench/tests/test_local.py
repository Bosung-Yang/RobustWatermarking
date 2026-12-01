"""CPU smoke tests. Run from the project root:

    python tests/test_local.py                    # attacks, DWT-DCT, pipeline end-to-end
    python tests/test_local.py --videoseal REPO   # + VideoSeal family (downloads checkpoints)
    python tests/test_local.py --tiny-sd          # + in-generation methods on a tiny random SD pipeline

The tiny-SD test only checks that the code paths run (shapes, hooks, inversion, gradients);
a randomly initialised model cannot show that the watermark is actually recovered.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wmbench import analysis, pipeline  # noqa: E402
from wmbench.attacks import ATTACKS, AttackContext, apply_chain, build_chains, chain_name  # noqa: E402
from wmbench.config import chains_for, load_config  # noqa: E402
from wmbench.utils import message_for, psnr, save_png  # noqa: E402


REAL_IMAGES: list = []  # filled from --images; synthetic images are used otherwise
VIDEOSEAL = [None, None]  # (repo, cache) from --videoseal / --cache


def smooth_image(seed, size=512):
    if REAL_IMAGES:
        from wmbench.utils import center_square_resize, load_rgb

        return center_square_resize(load_rgb(REAL_IMAGES[seed % len(REAL_IMAGES)]), size)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    img = np.stack([np.sin(2 * np.pi * (rng.random() * 3 * xx + rng.random() * 2 * yy) + rng.random() * 6)
                    for _ in range(3)], -1)
    img = (img + 1) * 100 + rng.normal(0, 8, img.shape) + 20
    return np.clip(img, 0, 255).astype(np.uint8)


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        check.failed += 1


check.failed = 0


def test_attacks(tmp):
    print("[attacks]")
    img = smooth_image(0)
    donor = tmp / "donor.png"
    save_png(smooth_image(1), donor)
    ctx = AttackContext(donor_paths=[donor])
    defaults = {"crop": {"keep": 0.25}, "crop_mask": {"keep": 0.25}, "resize": {"scale": 0.5}}
    for name in ATTACKS:
        spec = {"name": name, **defaults.get(name, {})}
        out = apply_chain(img, [spec], "img0", ctx)
        check(out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3, f"{name} -> {out.shape}")
    check(apply_chain(img, [{"name": "crop", "keep": 0.25}], "a").shape == (256, 256, 3), "real crop keeps 25% area")
    check(apply_chain(img, [{"name": "crop_mask", "keep": 0.25}], "a").shape == img.shape, "crop_mask keeps size")
    import cv2

    from wmbench.attacks import crop as crop_fn, crop_resize as crop_resize_fn

    cr = crop_resize_fn(img, np.random.default_rng(7), ctx, keep=0.25)
    real = crop_fn(img, np.random.default_rng(7), ctx, keep=0.25)

    check(cr.shape == img.shape and np.abs(cv2.resize(real, (512, 512)).astype(int) - cr.astype(int)).mean() < 1,
          "crop_resize = same box as crop, resized back to the original size")
    a1 = apply_chain(img, [{"name": "gaussian_noise", "sigma": 10}], "same", ctx)
    a2 = apply_chain(img, [{"name": "gaussian_noise", "sigma": 10}], "same", ctx)
    check(np.array_equal(a1, a2), "attack randomness is deterministic per image id")
    rj = apply_chain(img, [{"name": "resize", "scale": 0.5}, {"name": "jpeg", "q": 50}], "o")
    jr = apply_chain(img, [{"name": "jpeg", "q": 50}, {"name": "resize", "scale": 0.5}], "o")
    check(not np.array_equal(rj, jr), "order matters: resize>jpeg != jpeg>resize")
    cfg = load_config()
    full, lite = chains_for(cfg, "full"), chains_for(cfg, "lite")
    names = [chain_name(c) for c in full]
    check(len(names) == len(set(names)), f"full grid: {len(full)} unique chains, lite: {len(lite)}")
    check(sum(c.count(">") == 1 for c in names) == 12 and sum(c.count(">") == 2 for c in names) == 24,
          "4 ops -> 12 ordered pairs + 24 ordered triples")
    check(len(build_chains({"identity": False, "singles": {"jpeg": {"q": [1, 2]}, "rotate": {"deg": [3]}}})) == 3,
          "singles sweep")

    from wmbench.attacks import crop_mask as mask_fn, crop_pad, shift, zoom

    r = lambda: np.random.default_rng(3)  # noqa: E731
    check(np.array_equal(crop_pad(img, r(), ctx, 0.5, anchor="orig"), mask_fn(img, r(), ctx, 0.5)),
          "crop_pad(anchor=orig) == crop_mask")
    check(np.array_equal(shift(img, r(), ctx, 0), img) and np.array_equal(zoom(img, r(), ctx, 1.0), img),
          "shift(0) and zoom(1) are identities")
    check(chain_name([{"name": "crop_mask", "keep": 0.5, "position": "random"}]) == "crop_mask(keep=0.5,position=random)",
          "black crop_mask keeps the exp1 chain name")
    save_png(smooth_image(2), tmp / "cov.png")
    cctx = AttackContext(donor_paths=[donor], cover_dir=str(tmp))
    out = apply_chain(smooth_image(2), [{"name": "crop_mask", "keep": 0.5, "fill": "cover"}], "cov", cctx)
    check(np.array_equal(out, smooth_image(2)), "fill=cover on the unwatermarked image returns it unchanged")
    check(len(chains_for(cfg, "crop_study")) > 100 and len(chains_for(cfg, "crop_study_lite")) >= 10,
          "crop_study presets build")


def test_persistence(tmp):
    print("[persistence]")
    import time

    from wmbench.utils import RowBuffer, append_csv, append_jsonl, read_csv_keys, read_jsonl

    j = tmp / "p" / "m.jsonl"
    append_jsonl(j, [{"id": "a"}])
    with open(j, "a", encoding="utf-8") as f:  # simulate a session killed mid-write
        f.write('{"id": "b", "ms')
    check([r["id"] for r in read_jsonl(j)] == ["a"], "partial JSONL line is ignored on read")
    append_jsonl(j, [{"id": "c"}])
    check([r["id"] for r in read_jsonl(j)] == ["a", "c"], "partial JSONL line is dropped before the next append")

    c = tmp / "p" / "r.csv"
    append_csv(c, [{"k": 1, "v": 2}], ["k", "v"])
    with open(c, "a", encoding="utf-8") as f:
        f.write("2,")
    append_csv(c, [{"k": 3, "v": 4}], ["k", "v"])
    check(read_csv_keys(c, ["k"]) == {("1",), ("3",)}, "partial CSV row is dropped before the next append")

    written = []
    buf = RowBuffer(lambda rows: written.extend(rows), every=100, secs=0.05)
    buf.add({"x": 1})
    time.sleep(0.1)
    buf.add({"x": 2})
    check(len(written) == 2, "RowBuffer flushes on time, not only on row count")
    try:
        with RowBuffer(lambda rows: written.extend(rows), every=100, secs=100) as b2:
            b2.add({"x": 3})
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    check(len(written) == 3, "RowBuffer flushes pending rows when interrupted")


def test_dwtdct():
    print("[dwtdct]")
    from wmbench.methods import build_method

    m = build_method("dwtdct", nbits=48)
    accs = []
    for i in range(4):
        img = smooth_image(3 + i)
        msg = message_for(f"x{i}", 48)
        wm = m.embed(img, msg)
        accs.append(float((m.detect(wm).bits == msg).mean()))
    # DWT-DCT is strongly image dependent (some images decode at ~0.7 even without attack)
    check(max(accs) > 0.95, f"identity bit acc per image {np.round(accs, 3)}, PSNR {psnr(img, wm):.1f} dB")
    return m


def test_pipeline(tmp, method):
    print(f"[pipeline: {method.name}]")
    run = tmp / "run"
    for i in range(3):
        save_png(smooth_image(10 + i), run / "data" / "covers" / f"c{i}.png")
    for i in range(2):
        save_png(smooth_image(20 + i), run / "data" / "donors" / f"d{i}.png")
    chains = build_chains({"identity": True, "singles": {"jpeg": {"q": [50]}, "crop": {"keep": [0.5]},
                                                          "patch_insert": {"area": [0.05]},
                                                          "paste_into_host": {"area": [0.25]}},
                           "compositions": {"ops": [{"name": "resize", "scale": 0.75}, {"name": "jpeg", "q": 80}],
                                            "lengths": [2]}})
    pipeline.embed_posthoc(method, run)
    pipeline.attack_detect(method, run, chains, flush_every=5)
    n1 = len(analysis.load_results(run))
    pipeline.attack_detect(method, run, chains)  # resume: nothing new
    df = analysis.load_results(run)
    check(n1 == len(df) == 3 * 2 * len(chains), f"{len(df)} rows, resume adds nothing")
    summ = analysis.summary(df, fpr=0.34)
    ident = summ[summ.attack == "identity"].iloc[0]
    check(ident["bit_acc"] > 0.6, f"identity bit acc {ident['bit_acc']:.3f} (DWT-DCT is image dependent)")
    check(len(analysis.order_effects(summ)) == 1, "order-effect table has the resize/jpeg pair")
    check(analysis.per_bit_accuracy(df, method.name).shape[1] == method.nbits, "per-bit matrix")
    print(summ[["attack", "bit_acc", "tpr@0.34", "fail_rate"]].to_string(index=False))


def test_videoseal(repo, cache):
    print("[videoseal family]")
    from wmbench.methods import build_method

    paths = {"videoseal_repo": repo, "videoseal_cache": f"{cache}/videoseal", "baseline_dir": f"{cache}/wm_torchscript"}
    img = smooth_image(7, 256)
    for name in ("videoseal", "trustmark", "hidden"):
        m = build_method(name, paths, device="cpu")
        msg = message_for("z", m.nbits)
        wm = m.embed(img, msg)
        acc = float((m.detect(wm).bits == msg).mean())
        check(acc > 0.9, f"{name}: {m.nbits} bits, identity bit acc {acc:.3f}, PSNR {psnr(img, wm):.1f} dB")


def test_tiny_sd():
    print("[in-generation methods on tiny random SD]")
    from wmbench.methods.gaussian_shading import GaussianShading
    from wmbench.methods.treering import TreeRing

    tiny = "hf-internal-testing/tiny-stable-diffusion-torch"
    kw = dict(model_id=tiny, steps=4, height=64, width=64, device="cpu")
    tr = TreeRing(inv_steps=4, w_radius=6, **kw)
    wm, clean = tr.generate("a cat", 1, None)
    check(wm.shape == clean.shape == (64, 64, 3), f"treering generate {wm.shape}")
    check(isinstance(tr.detect(wm).score, float), "treering detect score")
    gs = GaussianShading(inv_steps=4, hw=4, **kw)
    msg = message_for("g", gs.nbits)
    wm, _ = gs.generate("a dog", 2, msg)
    d = gs.detect(wm)
    check(len(d.bits) == gs.nbits, f"gaussian shading {gs.nbits} bits decoded")
    if VIDEOSEAL[0]:
        from wmbench.methods.guidance import GuidanceWM

        gw = GuidanceWM(videoseal_repo=VIDEOSEAL[0], videoseal_cache=VIDEOSEAL[1], guided_steps=2, **kw)
        msg = message_for("v", gw.nbits)
        wm, clean = gw.generate("a fox", 4, msg)
        stats = gw.last_stats
        check(not np.array_equal(wm, clean) and len(stats.get("aug_bit_acc", [])) == 6,
              f"guidance runs with 6 augmentations, last step stats {stats}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videoseal", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--tiny-sd", action="store_true")
    ap.add_argument("--images", nargs="*", default=[], help="real photos to test on instead of synthetic images")
    a = ap.parse_args()
    REAL_IMAGES.extend(a.images)
    tmp = Path(tempfile.mkdtemp(prefix="wmbench_"))
    if a.videoseal:
        VIDEOSEAL[:] = [a.videoseal, f"{a.cache or tmp / 'cache'}/videoseal"]
    try:
        test_attacks(tmp)
        test_persistence(tmp)
        m = test_dwtdct()
        test_pipeline(tmp, m)
        if a.videoseal:
            test_videoseal(a.videoseal, a.cache or str(tmp / "cache"))
        if a.tiny_sd:
            test_tiny_sd()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED:", check.failed if check.failed else "none")
    sys.exit(1 if check.failed else 0)
