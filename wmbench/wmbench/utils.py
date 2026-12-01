"""I/O helpers, deterministic messages, CSV/JSONL persistence and environment setup."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def setup_cache_dirs(root: str | os.PathLike) -> None:
    """Point HF / torch caches at `root`. Must be called before importing diffusers / huggingface_hub.

    On Colab use a local VM path (e.g. /content/hf_cache), not Google Drive: multi-GB files
    written through the Drive mount can be read back truncated ("Unable to load weights").
    """
    root = Path(root)
    (root / "hf").mkdir(parents=True, exist_ok=True)
    (root / "torch").mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root / "hf")
    os.environ["TORCH_HOME"] = str(root / "torch")


def get_device(prefer: str | None = None):
    import torch

    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------

def load_rgb(path: str | os.PathLike) -> np.ndarray:
    """Load an image as uint8 HxWx3 RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def save_png(img: np.ndarray, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, format="PNG")


def center_square_resize(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    crop = Image.fromarray(img[top:top + s, left:left + s])
    return np.asarray(crop.resize((size, size), Image.BICUBIC), dtype=np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------

def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from arbitrary parts (stable across runs/machines)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def message_for(image_id: str, nbits: int, salt: str = "msg") -> np.ndarray:
    """Random but reproducible message for an image."""
    rng = np.random.default_rng(stable_seed(salt, image_id, nbits))
    return rng.integers(0, 2, size=nbits).astype(bool)


def bits_to_str(bits: Iterable) -> str:
    return "".join("1" if b else "0" for b in bits)


def str_to_bits(s: str) -> np.ndarray:
    return np.array([c == "1" for c in s], dtype=bool)


# ---------------------------------------------------------------------------
# persistence (append-only, resumable)
# ---------------------------------------------------------------------------

def _repair_tail(path: Path) -> None:
    """If a previous session died mid-write, the file may end with a partial line.
    Drop it so the next append starts on a clean line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        content = f.read()
        cut = content.rfind(b"\n") + 1
        f.seek(cut)
        f.truncate()


def _sync(f) -> None:
    f.flush()
    try:
        os.fsync(f.fileno())  # push through the Drive FUSE mount instead of waiting for it
    except OSError:
        pass


def append_jsonl(path: str | os.PathLike, rows: list[dict]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        _sync(f)


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # partial last line from an interrupted session
                    pass
    return out


def append_csv(path: str | os.PathLike, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
        _sync(f)


def read_csv_keys(path: str | os.PathLike, key_fields: list[str]) -> set[tuple]:
    path = Path(path)
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {tuple(row.get(k) for k in key_fields) for row in csv.DictReader(f)}


class RowBuffer:
    """Buffer rows and write them every `every` rows or `secs` seconds, whichever comes first.

    with RowBuffer(lambda rows: append_csv(p, rows, F), every=50, secs=60) as buf:
        buf.add(row)
    Leaving the block (normally or through an exception / KeyboardInterrupt) flushes the rest.
    """

    def __init__(self, write_fn, every: int = 50, secs: float = 60.0):
        import time

        self._time = time.time
        self.write_fn, self.every, self.secs = write_fn, every, secs
        self.rows: list[dict] = []
        self.last = self._time()
        self.written = 0

    def add(self, row: dict) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.every or self._time() - self.last >= self.secs:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.write_fn(self.rows)
            self.written += len(self.rows)
            self.rows = []
        self.last = self._time()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush()
        return False
