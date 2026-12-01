"""Resumable stages: embed (post-hoc) / generate (in-generation) -> attack + detect.

Run directory layout (put it on Google Drive):
    <run_root>/data/covers/*.png        evaluation covers (post-hoc negatives)
    <run_root>/data/donors/*.png        never-watermarked images for patch/paste attacks
    <run_root>/data/prompts.jsonl       prompts for in-generation methods
    <run_root>/wm/<method>/<id>.png     watermarked images
    <run_root>/neg/<method>/<id>.png    unwatermarked counterparts of generated images (same prompt+seed)
    <run_root>/meta/<method>.jsonl      one line per image: id, message, PSNR/SSIM, prompt, seed
    <run_root>/results/<method>.csv     one line per (image, watermarked?, attack chain)

Every stage skips work already on disk, so a Colab disconnect only loses the last unflushed rows.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .attacks import AttackContext, apply_chain, chain_family, chain_name
from .data import list_images, load_prompts
from .utils import (RowBuffer, append_csv, append_jsonl, bits_to_str, load_rgb, message_for, psnr, read_csv_keys,
                    read_jsonl, save_png, ssim, stable_seed, str_to_bits)

RESULT_FIELDS = ["method", "image_id", "is_wm", "attack", "family", "n_ops", "bit_acc", "soft_corr", "score",
                 "bits_correct", "height", "width", "ms", "error"]


def _progress(it, total=None, desc=""):
    try:
        from tqdm.auto import tqdm

        return tqdm(it, total=total, desc=desc)
    except ImportError:
        return it


# ---------------------------------------------------------------------------
# stage 1a: post-hoc embedding
# ---------------------------------------------------------------------------

def embed_posthoc(method, run_root, limit: int | None = None, flush_every: int = 20, flush_secs: float = 60) -> Path:
    run_root = Path(run_root)
    meta_path = run_root / "meta" / f"{method.name}.jsonl"
    done = {r["id"] for r in read_jsonl(meta_path)}
    covers = list_images(run_root / "data" / "covers")[:limit]
    with RowBuffer(lambda rows: append_jsonl(meta_path, rows), flush_every, flush_secs) as buf:
        for p in _progress(covers, desc=f"embed {method.name}"):
            if p.stem in done:
                continue
            img = load_rgb(p)
            msg = message_for(p.stem, method.nbits)
            t0 = time.time()
            wm = method.embed(img, msg)
            dt = time.time() - t0
            save_png(wm, run_root / "wm" / method.name / f"{p.stem}.png")
            buf.add({"id": p.stem, "msg": bits_to_str(msg), "psnr": psnr(img, wm), "ssim": ssim(img, wm),
                     "embed_s": round(dt, 4)})
    return meta_path


# ---------------------------------------------------------------------------
# stage 1b: in-generation watermarking
# ---------------------------------------------------------------------------

def generate(method, run_root, limit: int | None = None, flush_every: int = 1, flush_secs: float = 60) -> Path:
    """For each prompt: watermarked image and the unwatermarked image from the same prompt and seed.
    Generation is slow, so by default every image is committed to disk immediately."""
    run_root = Path(run_root)
    meta_path = run_root / "meta" / f"{method.name}.jsonl"
    done = {r["id"] for r in read_jsonl(meta_path)}
    prompts = load_prompts(run_root / "data" / "prompts.jsonl")[:limit]
    with RowBuffer(lambda rows: append_jsonl(meta_path, rows), flush_every, flush_secs) as buf:
        for item in _progress(prompts, desc=f"generate {method.name}"):
            pid = item["id"]
            if pid in done:
                continue
            msg = message_for(pid, method.nbits) if method.nbits else None
            seed = stable_seed("gen", pid)
            t0 = time.time()
            wm, clean = method.generate(item["prompt"], seed, msg)
            dt = time.time() - t0
            save_png(wm, run_root / "wm" / method.name / f"{pid}.png")
            save_png(clean, run_root / "neg" / method.name / f"{pid}.png")
            buf.add({"id": pid, "prompt": item["prompt"], "seed": seed,
                     "msg": bits_to_str(msg) if msg is not None else "",
                     "psnr": psnr(clean, wm), "ssim": ssim(clean, wm), "gen_s": round(dt, 2)})
    return meta_path


# ---------------------------------------------------------------------------
# stage 2: attacks + detection
# ---------------------------------------------------------------------------

def _score_row(det, msg: np.ndarray | None) -> dict:
    out = {"bit_acc": "", "soft_corr": "", "score": "", "bits_correct": ""}
    if msg is not None and len(msg) and det.bits is not None and len(det.bits) == len(msg):
        correct = det.bits == msg
        out["bit_acc"] = float(correct.mean())
        out["bits_correct"] = bits_to_str(correct)
        if det.soft is not None:
            s = np.asarray(det.soft, dtype=np.float64)
            denom = np.abs(s).mean()
            out["soft_corr"] = float((s * (2 * msg - 1)).mean() / denom) if denom > 0 else 0.0
    if det.score is not None:
        out["score"] = float(det.score)
    elif out["soft_corr"] != "":
        out["score"] = out["soft_corr"]
    elif out["bit_acc"] != "":
        out["score"] = out["bit_acc"]
    return out


def _detect_into(method, pending: list, buf) -> None:
    """Decode [(row, image, message), ...] with one detect_batch call and add the rows to buf.
    `ms` is then the batch time divided by the batch size. If the batched call fails (e.g. out of
    memory), the images are decoded one at a time so that errors stay per row."""
    t0 = time.time()
    try:
        dets = method.detect_batch([att for _, att, _ in pending])
    except Exception as e:
        print(f"detect_batch failed ({type(e).__name__}: {e}); decoding one image at a time", flush=True)
        dets = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    if dets is not None:
        ms = round((time.time() - t0) * 1000 / len(pending), 1)
        for (row, _, msg), det in zip(pending, dets):
            row["ms"] = ms
            row.update(_score_row(det, msg))
            buf.add(row)
        return
    for row, att, msg in pending:
        try:
            t0 = time.time()
            det = method.detect(att)
            row["ms"] = round((time.time() - t0) * 1000, 1)
            row.update(_score_row(det, msg))
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        buf.add(row)


def _attack_detect_batched(method, img, image_id, is_wm, todo, msg, ctx, buf, batch: int) -> None:
    pending = []
    for chain, name in todo:
        row = {"method": method.name, "image_id": image_id, "is_wm": is_wm, "attack": name,
               "family": chain_family(chain), "n_ops": len(chain), "error": ""}
        try:
            att = apply_chain(img, chain, image_id, ctx)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"[:200]
            buf.add(row)
            continue
        row["height"], row["width"] = att.shape[:2]
        pending.append((row, att, msg))
        if len(pending) == batch:
            _detect_into(method, pending, buf)
            pending = []
    if pending:
        _detect_into(method, pending, buf)


def attack_detect(method, run_root, chains: list[list[dict]], limit: int | None = None, include_neg: bool = True,
                  flush_every: int = 200, flush_secs: float = 60, ids: list[str] | None = None,
                  results_dir: str | Path | None = None, neg_limit: int | None = None,
                  neg_chains: set[str] | None = None, batch: int = 1) -> Path:
    """Apply every chain to every watermarked image (and its unwatermarked counterpart) and decode.

    The negative of a post-hoc method is the original cover; of an in-generation method, the image
    generated from the same prompt and seed without watermark. A watermarked image and its negative
    get exactly the same attack randomness (crop box, noise, donor patch).
    neg_limit / neg_chains restrict negatives to the first N images / to the named chains (cost control
    for slow detectors; TPR thresholds only need identity negatives).
    batch > 1: methods with detect_batch (Tree-Ring, Gaussian Shading) decode up to `batch` attacked
    versions of the same image in one batched DDIM inversion.
    """
    run_root = Path(run_root)
    meta = read_jsonl(run_root / "meta" / f"{method.name}.jsonl")
    if not meta:
        raise RuntimeError(f"no meta for {method.name}: run embed_posthoc/generate first")
    if ids is not None:
        keep = set(ids)
        meta = [m for m in meta if m["id"] in keep]
    meta = meta[:limit]
    res_path = Path(results_dir or run_root / "results") / f"{method.name}.csv"
    done = read_csv_keys(res_path, ["image_id", "is_wm", "attack"])
    neg_dir = run_root / ("data/covers" if method.kind == "posthoc" else f"neg/{method.name}")
    ctx = AttackContext(donor_paths=list_images(run_root / "data" / "donors"), cover_dir=str(neg_dir))
    names = [chain_name(c) for c in chains]

    neg_ids = {m["id"] for m in meta[:neg_limit]} if include_neg else set()
    jobs = [(m, w) for m in meta for w in (1, 0) if w == 1 or m["id"] in neg_ids]
    use_batch = batch > 1 and hasattr(method, "detect_batch")
    with RowBuffer(lambda rows: append_csv(res_path, rows, RESULT_FIELDS), flush_every, flush_secs) as buf:
        for m, is_wm in _progress(jobs, desc=f"attack+detect {method.name}"):
            todo = [(c, n) for c, n in zip(chains, names) if (m["id"], str(is_wm), n) not in done
                    and (is_wm or neg_chains is None or n in neg_chains)]
            if not todo:
                continue
            path = (run_root / "wm" / method.name / f"{m['id']}.png") if is_wm else (neg_dir / f"{m['id']}.png")
            img = load_rgb(path)
            msg = str_to_bits(m["msg"]) if m.get("msg") else None
            if use_batch:
                _attack_detect_batched(method, img, m["id"], is_wm, todo, msg, ctx, buf, batch)
                continue
            for chain, name in todo:
                row = {"method": method.name, "image_id": m["id"], "is_wm": is_wm, "attack": name,
                       "family": chain_family(chain), "n_ops": len(chain), "error": ""}
                try:
                    att = apply_chain(img, chain, m["id"], ctx)
                    row["height"], row["width"] = att.shape[:2]
                    t0 = time.time()
                    det = method.detect(att)
                    row["ms"] = round((time.time() - t0) * 1000, 1)
                    row.update(_score_row(det, msg))
                except Exception as e:  # keep going: a failed decode is a data point, not a crash
                    row["error"] = f"{type(e).__name__}: {e}"[:200]
                buf.add(row)
    print(f"{method.name}: {buf.written} new rows -> {res_path}")
    return res_path


def pool_images(run_root, source_dir, n: int, size: int = 512, min_side: int = 384) -> list:
    """Unwatermarked natural images for estimating low false-positive rates: COCO val images that are
    neither covers nor donors, center-cropped to size x size on the fly (list of (id, path))."""
    run_root = Path(run_root)
    used = {p.stem for d in ("covers", "donors") for p in (run_root / "data" / d).glob("*.png")}
    files = sorted(p for p in Path(source_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                   and p.stem not in used)
    return [(p.stem, p) for p in files][: n * 2]  # filtered by min_side while loading


def detect_pool(method, run_root, source_dir, chains: list[list[dict]], n: int = 4000, size: int = 512,
                min_side: int = 384, results_dir: str | Path | None = None,
                flush_every: int = 500, flush_secs: float = 60) -> Path:
    """Negatives only (is_wm=0) on the extra pool; results go to <results_dir>/<method>.csv."""
    from .utils import center_square_resize

    run_root = Path(run_root)
    res_path = Path(results_dir or run_root / "results_negpool") / f"{method.name}.csv"
    done = read_csv_keys(res_path, ["image_id", "is_wm", "attack"])
    ctx = AttackContext(donor_paths=list_images(run_root / "data" / "donors"))
    names = [chain_name(c) for c in chains]
    used = 0
    with RowBuffer(lambda rows: append_csv(res_path, rows, RESULT_FIELDS), flush_every, flush_secs) as buf:
        for iid, path in _progress(pool_images(run_root, source_dir, n, size, min_side), desc=f"negpool {method.name}"):
            if used >= n:
                break
            todo = [(c, nm) for c, nm in zip(chains, names) if (iid, "0", nm) not in done]
            img = load_rgb(path)
            if min(img.shape[:2]) < min_side:
                continue
            used += 1
            if not todo:
                continue
            img = center_square_resize(img, size)
            msg = message_for(iid, method.nbits) if method.nbits else None
            for chain, name in todo:
                row = {"method": method.name, "image_id": iid, "is_wm": 0, "attack": name,
                       "family": chain_family(chain), "n_ops": len(chain), "error": ""}
                try:
                    att = apply_chain(img, chain, iid, ctx)
                    row["height"], row["width"] = att.shape[:2]
                    t0 = time.time()
                    det = method.detect(att)
                    row["ms"] = round((time.time() - t0) * 1000, 1)
                    row.update(_score_row(det, msg))
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:200]
                buf.add(row)
    print(f"{method.name}: {buf.written} new pool rows -> {res_path}")
    return res_path
