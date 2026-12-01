"""Common interface for all watermarking methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """Output of a detector on one image.

    bits  : hard decoded message (bool array) for multi-bit methods, else None
    soft  : signed per-bit evidence (>0 means bit 1), same length as bits, optional
    score : method-specific detection statistic, higher = more likely watermarked.
            Optional for multi-bit methods: the pipeline then scores with bit accuracy
            against the reference message.
    """

    bits: np.ndarray | None = None
    soft: np.ndarray | None = None
    score: float | None = None


class WatermarkMethod:
    """Base class.

    kind = "posthoc"   : implements embed(img, msg) -> img
    kind = "generative": implements generate(prompt, seed, msg) -> (wm_img, clean_img)
    Both implement detect(img) -> Detection.

    Images are uint8 HxWx3 RGB numpy arrays. Messages are bool arrays of length nbits
    (nbits = 0 for zero-bit schemes such as Tree-Ring).
    """

    name: str = "base"
    kind: str = "posthoc"
    nbits: int = 0

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def generate(self, prompt: str, seed: int, msg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def detect(self, img: np.ndarray) -> Detection:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "kind": self.kind, "nbits": self.nbits}


def to_tensor01(img: np.ndarray, device=None):
    import torch

    img = np.ascontiguousarray(img)
    if not img.flags.writeable:
        img = img.copy()
    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return t.to(device) if device is not None else t


def to_uint8(t) -> np.ndarray:
    """(1,3,H,W) or (3,H,W) float tensor in [0,1] -> uint8 HxWx3."""
    if t.dim() == 4:
        t = t[0]
    return (t.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
