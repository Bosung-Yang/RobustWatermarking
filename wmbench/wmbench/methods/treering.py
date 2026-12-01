"""Tree-Ring (Wen et al., NeurIPS 2023), zero-bit, re-implemented on SDBackbone.

Follows the official code (YuxinWenRick/tree-ring-watermark, optim_utils.py) with the
settings of its README: w_channel=3, w_pattern="ring", w_radius=10, w_mask_shape="circle",
w_injection="complex", w_measurement="l1_complex", 50 sampling and 50 inversion steps,
inversion with the empty prompt and guidance 1.
Detection score = -L1 distance in the masked Fourier region (higher = watermarked).
"""

from __future__ import annotations

import numpy as np
import torch

from .base import Detection, WatermarkMethod
from .sd_common import DEFAULT_MODEL, get_backbone


def _circle_mask(size, r):
    x0 = y0 = size // 2
    y, x = np.ogrid[:size, :size]
    y = y[::-1]
    return ((x - x0) ** 2 + (y - y0) ** 2) <= r ** 2


class TreeRing(WatermarkMethod):
    kind = "generative"
    nbits = 0

    def __init__(self, model_id: str = DEFAULT_MODEL, w_channel: int = 3, w_radius: int = 10, w_seed: int = 999999,
                 steps: int = 50, inv_steps: int = 50, cfg: float = 7.5, height: int = 512, width: int = 512,
                 device: str | None = None, name: str = "treering"):
        self.name = name
        self.sd = get_backbone(model_id, device)
        self.steps, self.inv_steps, self.cfg = steps, inv_steps, cfg
        self.height, self.width = height, width
        shape = self.sd.latent_shape(height, width)
        size = shape[-1]

        mask = torch.zeros(shape, dtype=torch.bool)
        mask[:, w_channel] = torch.from_numpy(_circle_mask(size, w_radius).copy())
        g = torch.Generator("cpu").manual_seed(w_seed)
        gt_init = torch.randn(shape, generator=g)
        gt = torch.fft.fftshift(torch.fft.fft2(gt_init), dim=(-1, -2))
        tmp = gt.clone()
        for i in range(w_radius, 0, -1):
            m = torch.from_numpy(_circle_mask(size, i).copy())
            for j in range(gt.shape[1]):
                gt[:, j, m] = tmp[0, j, 0, i].item()
        self.mask = mask.to(self.sd.device)
        self.gt = gt.to(self.sd.device)

    def _inject(self, z: torch.Tensor) -> torch.Tensor:
        f = torch.fft.fftshift(torch.fft.fft2(z.float()), dim=(-1, -2))
        f[self.mask] = self.gt[self.mask].clone()
        return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-1, -2))).real.to(z.dtype)

    def generate(self, prompt, seed, msg=None):
        z = self.sd.randn(seed, self.height, self.width)
        z_wm = self.sd.sample(prompt, self._inject(z), self.steps, self.cfg)
        z_cl = self.sd.sample(prompt, z, self.steps, self.cfg)
        return self.sd.latents_to_uint8(z_wm), self.sd.latents_to_uint8(z_cl)

    def _score(self, zT: torch.Tensor) -> Detection:
        f = torch.fft.fftshift(torch.fft.fft2(zT.float()), dim=(-1, -2))
        dist = torch.abs(f[self.mask] - self.gt[self.mask]).mean().item()
        return Detection(score=-dist)

    def detect(self, img: np.ndarray) -> Detection:
        return self._score(self.sd.invert(self.sd.encode(img, (self.height, self.width)), self.inv_steps))

    def detect_batch(self, imgs: list[np.ndarray]) -> list[Detection]:
        """detect() for several images with one batched inversion (fp16 kernels may differ in the last bits)."""
        z0 = torch.cat([self.sd.encode(im, (self.height, self.width)) for im in imgs])
        zT = self.sd.invert(z0, self.inv_steps)
        return [self._score(zT[i:i + 1]) for i in range(len(imgs))]
