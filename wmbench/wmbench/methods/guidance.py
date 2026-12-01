"""Guidance Watermarking (Gesny et al., ICLR 2026), fast variant, on SDBackbone + VideoSeal decoder.

The official repo back-propagates through the remaining diffusion steps and needs a whitening
file that is not distributed. This re-implementation follows the paper's Sec. 4.5 simplifications:
  * the gradient is taken w.r.t. the predicted clean latent x0 (identity approximation of the
    backward diffusion), through the VAE decoder and the watermark decoder,
  * guidance is only applied during the last `guided_steps` steps,
  * gradients of the per-augmentation losses are combined with PCGrad, then clipped
    (top-`top_percent` magnitude clipping and max-norm, as in the official update_noise),
  * eps' = eps - wm_scale * sqrt(1 - abar) * g     (g = d cos(logits, key) / d x0).
Loss: cosine similarity between decoder logits and the antipodal message (official `cossim`).
Augmentations (official standard_ssig.yaml): identity, JPEG 50 & 80, brightness +0.2,
contrast x2, center crop with factor 0.5 (half of each side, i.e. 25% of the area, as in the
official CenterCrop). JPEG uses a straight-through estimator.

Detector: VideoSeal v1.0 (256 bits), i.e. the "G-VS" configuration of the paper, used in its
multi-bit mode (bit accuracy), which does not need the whitening matrix.
Because the aggregated gradient is max-norm clipped (0.3) before scaling, the official step size
wm_scale=250 (configs/test_params/sd2.yaml) is the default here too, but the gradient direction
differs from the full back-propagation, so check the operating point in the notebook
(paper, SD2: PSNR ~18-20 dB vs the unwatermarked image, near-perfect bit accuracy).
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from .base import Detection, WatermarkMethod
from .posthoc_videoseal import VideoSealFamily
from .sd_common import DEFAULT_MODEL, get_backbone


def _jpeg_st(x: torch.Tensor, q: int) -> torch.Tensor:
    """Straight-through JPEG on a (B,3,H,W) [0,1] tensor."""
    import cv2

    outs = []
    for img in x.detach().float().clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        outs.append(torch.from_numpy(dec).permute(2, 0, 1).float() / 255)
    y = torch.stack(outs).to(x.device, x.dtype)
    return x + (y - x).detach()


def _center_crop(x, factor):
    """Official transforms/geometric.py::CenterCrop: `factor` scales each side (0.5 keeps 25% of the area)."""
    h, w = x.shape[-2:]
    ch, cw = int(factor * h), int(factor * w)
    t, l = (h - ch) // 2, (w - cw) // 2
    return x[..., t:t + ch, l:l + cw]


DEFAULT_AUGS = {
    "identity": lambda x: x,
    "jpeg50": lambda x: _jpeg_st(x, 50),
    "jpeg80": lambda x: _jpeg_st(x, 80),
    "brightness": lambda x: (x + 0.2).clamp(0, 1),
    "contrast": lambda x: ((x - x.mean(dim=(1, 2, 3), keepdim=True)) * 2 + x.mean(dim=(1, 2, 3), keepdim=True)).clamp(0, 1),
    "center_crop": lambda x: _center_crop(x, 0.5),
}


def pcgrad(grads: list[torch.Tensor]) -> torch.Tensor:
    """Project conflicting gradients (Yu et al. 2020), same pairing as the official aggregation.py."""
    adjusted = [g.clone() for g in grads]
    order = list(range(len(grads)))
    random.shuffle(order)
    for i, j in zip(range(len(grads)), order):
        if i == j:
            continue
        dot = (adjusted[i] * grads[j]).sum()
        if dot < 0:
            adjusted[i] -= dot / (grads[j].norm() ** 2 + 1e-12) * grads[j]
    return torch.stack(adjusted).mean(0)


class GuidanceWM(WatermarkMethod):
    kind = "generative"

    def __init__(self, model_id: str = DEFAULT_MODEL, videoseal_repo: str | None = None,
                 videoseal_cache: str | None = None, steps: int = 25, guided_steps: int = 15, cfg: float = 7.5,
                 wm_scale: float = 250.0, top_percent: float = 0.1, max_norm: float = 0.3,
                 augs: list[str] | None = None, height: int = 512, width: int = 512, device: str | None = None,
                 vae_checkpointing: bool = True, name: str = "guidance_vs"):
        self.name = name
        self.sd = get_backbone(model_id, device)
        if vae_checkpointing:
            # back-propagating through the VAE decoder at 512x512 is what fills the GPU; recomputing
            # activations instead of storing them lets the method run on 6 GB cards (RTX 2060)
            self.sd.vae.enable_gradient_checkpointing()
        self.decoder = VideoSealFamily("videoseal", repo_dir=videoseal_repo, ckpt_cache=videoseal_cache,
                                       device=str(self.sd.device))
        for p in self.decoder.model.parameters():
            p.requires_grad_(False)
        self.nbits = self.decoder.nbits
        self.steps, self.guided_steps, self.cfg = steps, guided_steps, cfg
        self.wm_scale, self.top_percent, self.max_norm = wm_scale, top_percent, max_norm
        self.augs = {k: DEFAULT_AUGS[k] for k in (augs or list(DEFAULT_AUGS))}
        self.height, self.width = height, width
        self.last_stats: dict = {}

    def _hook(self, msg):
        key = torch.from_numpy(msg.astype(np.float32) * 2 - 1).to(self.sd.device)[None]
        first_guided = self.steps - self.guided_steps

        def final_hook(i, t, z, eps, ab):
            if i < first_guided:
                return eps
            ab = ab.float()
            x0 = ((z.float() - (1 - ab).sqrt() * eps.float()) / ab.sqrt()).detach().requires_grad_(True)
            grads, accs = [], []
            with torch.enable_grad():
                img = self.sd.decode(x0)
                for aug in self.augs.values():
                    logits = self.decoder.logits(aug(img)).float()
                    loss = F.cosine_similarity(logits, key, dim=-1).sum()
                    (g,) = torch.autograd.grad(loss, x0, retain_graph=True)
                    grads.append(g)
                    accs.append(((logits > 0) == (key > 0)).float().mean().item())
            g = pcgrad(grads)
            k = max(1, int(g.numel() * self.top_percent))
            thr = g.abs().flatten().topk(k).values[-1]
            g = g.clamp(-thr, thr)
            n = g.norm()
            if n > self.max_norm:
                g = g * (self.max_norm / n)
            self.last_stats = {"step": i, "aug_bit_acc": accs}
            if torch.isnan(g).any():
                return eps
            return eps.float() - self.wm_scale * (1 - ab).sqrt() * g

        return final_hook

    def generate(self, prompt, seed, msg):
        z = self.sd.randn(seed, self.height, self.width)
        z_wm = self.sd.sample(prompt, z, self.steps, self.cfg, final_hook=self._hook(msg))
        z_cl = self.sd.sample(prompt, z, self.steps, self.cfg)
        return self.sd.latents_to_uint8(z_wm), self.sd.latents_to_uint8(z_cl)

    def detect(self, img: np.ndarray) -> Detection:
        return self.decoder.detect(img)
