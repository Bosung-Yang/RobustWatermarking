"""Gaussian Shading (Yang et al., CVPR 2024), multi-bit, re-implemented on SDBackbone.

Follows the non-ChaCha variant of the official code (bsmhmmlf/Gaussian-Shading, watermark.py)
with its defaults: channel_copy=1, hw_copy=8 -> 4*64*64/64 = 256 bits for 512x512 images,
50 sampling and 50 inversion steps, empty-prompt inversion with guidance 1.

The message is tiled ch x hw x hw times, XOR-ed with a secret key (one key per experiment,
seeded by key_seed), and each latent entry is drawn from the half of N(0,1) selected by its bit.
Detection inverts the image, takes signs, removes the key and majority-votes the copies.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import Detection, WatermarkMethod
from .sd_common import DEFAULT_MODEL, get_backbone


class GaussianShading(WatermarkMethod):
    kind = "generative"

    def __init__(self, model_id: str = DEFAULT_MODEL, ch: int = 1, hw: int = 8, key_seed: int = 0,
                 steps: int = 50, inv_steps: int = 50, cfg: float = 7.5, height: int = 512, width: int = 512,
                 device: str | None = None, name: str = "gaussian_shading"):
        self.name = name
        self.sd = get_backbone(model_id, device)
        self.steps, self.inv_steps, self.cfg = steps, inv_steps, cfg
        self.height, self.width = height, width
        _, C, L, L2 = self.sd.latent_shape(height, width)
        assert L == L2 and C % ch == 0 and L % hw == 0
        self.C, self.L, self.ch, self.hw = C, L, ch, hw
        self.wm_shape = (C // ch, L // hw, L // hw)
        self.nbits = int(np.prod(self.wm_shape))
        self.threshold = 1 if ch == 1 and hw == 1 else ch * hw * hw // 2
        g = np.random.default_rng(key_seed)
        self.key = torch.from_numpy(g.integers(0, 2, size=(1, C, L, L))).to(torch.uint8)

    def _initial_latent(self, msg: np.ndarray, seed: int) -> torch.Tensor:
        wm = torch.from_numpy(msg.astype(np.uint8).reshape(1, *self.wm_shape))
        sd = wm.repeat(1, self.ch, self.hw, self.hw)
        m = (sd + self.key) % 2
        g = torch.Generator("cpu").manual_seed(int(seed))
        u = torch.rand(m.shape, generator=g, dtype=torch.float64).clamp(1e-7, 1 - 1e-7)
        z = torch.special.ndtri((u + m.double()) / 2.0)  # truncated normal on the half chosen by m
        return z.to(self.sd.device, self.sd.dtype)

    def generate(self, prompt, seed, msg):
        z_wm = self.sd.sample(prompt, self._initial_latent(msg, seed), self.steps, self.cfg)
        z_cl = self.sd.sample(prompt, self.sd.randn(seed, self.height, self.width), self.steps, self.cfg)
        return self.sd.latents_to_uint8(z_wm), self.sd.latents_to_uint8(z_cl)

    def detect(self, img: np.ndarray) -> Detection:
        return self._decode(self.sd.invert(self.sd.encode(img, (self.height, self.width)), self.inv_steps))

    def detect_batch(self, imgs: list[np.ndarray]) -> list[Detection]:
        """detect() for several images with one batched inversion (fp16 kernels may differ in the last bits)."""
        z0 = torch.cat([self.sd.encode(im, (self.height, self.width)) for im in imgs])
        zT = self.sd.invert(z0, self.inv_steps)
        return [self._decode(zT[i:i + 1]) for i in range(len(imgs))]

    def _decode(self, zT: torch.Tensor) -> Detection:
        rev = (zT.float().cpu() > 0).to(torch.uint8)
        sd = (rev + self.key) % 2
        c, h = self.ch, self.hw
        s, r = self.C // c, self.L // h
        votes = sd[0].reshape(c, s, h, r, h, r).sum(dim=(0, 2, 4)).float()  # (C/ch, L/hw, L/hw)
        soft = (votes - self.threshold - 0.5).flatten().numpy()
        return Detection(bits=soft > 0, soft=soft)
