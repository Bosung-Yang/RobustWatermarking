"""Cover images, donor images (for patch/paste attacks) and prompts."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np

from .utils import center_square_resize, load_rgb, save_png

COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"


def _download(url: str, dest: Path) -> Path:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def prepare_covers(run_root: str | os.PathLike, n_covers: int = 500, n_donors: int = 200, size: int = 512,
                   source_dir: str | None = None, scratch: str = "/content/tmp", seed: int = 0,
                   min_side: int = 384) -> dict:
    """Write `n_covers` evaluation images and `n_donors` disjoint donor images as size x size PNGs.

    source_dir: folder of images to sample from. If None, COCO val2017 is downloaded to `scratch`
    (local VM disk, ~800 MB) and only the selected images are copied to `run_root` (Drive).
    Images whose short side is below `min_side` are skipped. Most COCO images are 640x480, so the
    default allows a mild upscale (480 -> 512); requiring >= 512 keeps only ~7% of COCO.
    """
    run_root = Path(run_root)
    cover_dir, donor_dir = run_root / "data" / "covers", run_root / "data" / "donors"
    if source_dir is None:
        scratch = Path(scratch)
        z = _download(COCO_VAL_URL, scratch / "val2017.zip")
        src = scratch / "val2017"
        if not src.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(scratch)
        source_dir = src
    files = sorted(p for p in Path(source_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng = np.random.default_rng(seed)
    rng.shuffle(files)

    done_c = len(list(cover_dir.glob("*.png"))) if cover_dir.exists() else 0
    done_d = len(list(donor_dir.glob("*.png"))) if donor_dir.exists() else 0
    nc, nd = done_c, done_d
    for p in files:
        if nc >= n_covers and nd >= n_donors:
            break
        out_c, out_d = cover_dir / f"{p.stem}.png", donor_dir / f"{p.stem}.png"
        if out_c.exists() or out_d.exists():
            continue
        img = load_rgb(p)
        if min(img.shape[:2]) < min_side:
            continue
        img = center_square_resize(img, size)
        if nc < n_covers:
            save_png(img, out_c)
            nc += 1
        else:
            save_png(img, out_d)
            nd += 1
    print(f"covers: {nc} in {cover_dir}\ndonors: {nd} in {donor_dir}")
    return {"covers": str(cover_dir), "donors": str(donor_dir)}


def prepare_prompts(run_root: str | os.PathLike, n: int = 500, dataset: str = "Gustavosta/Stable-Diffusion-Prompts",
                    split: str = "test", seed: int = 0) -> str:
    """Prompts used by Tree-Ring, Gaussian Shading and Guidance Watermarking (Stable-Diffusion-Prompts)."""
    from datasets import load_dataset

    out = Path(run_root) / "data" / "prompts.jsonl"
    if out.exists():
        print(f"prompts already at {out}")
        return str(out)
    ds = load_dataset(dataset, split=split)
    col = "Prompt" if "Prompt" in ds.column_names else ds.column_names[0]
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for k, i in enumerate(idx):
            f.write(json.dumps({"id": f"p{k:05d}", "prompt": ds[int(i)][col]}, ensure_ascii=False) + "\n")
    print(f"{len(idx)} prompts -> {out}")
    return str(out)


def list_images(folder: str | os.PathLike) -> list[Path]:
    return sorted(Path(folder).glob("*.png"))


def load_prompts(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
