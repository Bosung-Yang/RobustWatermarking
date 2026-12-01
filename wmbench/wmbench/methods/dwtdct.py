"""Classical DWT-DCT watermark (invisible-watermark package, the one shipped with Stable Diffusion)."""

from __future__ import annotations

import cv2
import numpy as np

from .base import Detection, WatermarkMethod


class DwtDct(WatermarkMethod):
    kind = "posthoc"

    def __init__(self, nbits: int = 48, method: str = "dwtDct", name: str | None = None):
        self.nbits = nbits
        self.method = method
        self.name = name or method.lower()

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        from imwatermark import WatermarkEncoder

        enc = WatermarkEncoder()
        enc.set_watermark("bits", [int(b) for b in msg])
        bgr = enc.encode(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), self.method)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def detect(self, img: np.ndarray) -> Detection:
        from imwatermark import WatermarkDecoder

        dec = WatermarkDecoder("bits", self.nbits)
        bits = dec.decode(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), self.method)
        return Detection(bits=np.asarray(bits, dtype=bool))
