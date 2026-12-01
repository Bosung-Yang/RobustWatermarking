"""Shared Stable Diffusion backbone: DDIM sampling with hooks and DDIM inversion.

All in-generation methods (Tree-Ring, Gaussian Shading, Guidance) are written on
top of this single loop so that they share the scheduler, step count and inversion code.

Default model: sd2-community/stable-diffusion-2-1-base. The original
stabilityai/stable-diffusion-2-1-base repo used by Tree-Ring, Gaussian Shading and
Guidance Watermarking is no longer downloadable (HTTP 401); the community mirror has
the same weights.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

DEFAULT_MODEL = "sd2-community/stable-diffusion-2-1-base"

_BACKBONES: dict = {}


def get_backbone(model_id: str = DEFAULT_MODEL, device: str | None = None, dtype: str | None = None) -> "SDBackbone":
    """Cache one backbone per (model, device) so several methods share the weights."""
    key = (model_id, device, dtype)
    if key not in _BACKBONES:
        _BACKBONES[key] = SDBackbone(model_id, device, dtype)
    return _BACKBONES[key]


class SDBackbone:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None, dtype: str | None = None):
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        else:
            self.dtype = getattr(torch, dtype)
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=self.dtype, safety_checker=None,
                                                       requires_safety_checker=False)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(self.device)
        self.unet, self.vae = pipe.unet, pipe.vae
        self.tokenizer, self.text_encoder = pipe.tokenizer, pipe.text_encoder
        self.scheduler = pipe.scheduler
        self.vae_scale = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.sf = self.vae.config.scaling_factor
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        for m in (self.unet, self.vae, self.text_encoder):
            m.requires_grad_(False)

    # ---- shapes / seeds ---------------------------------------------------------
    def latent_shape(self, height=512, width=512):
        return (1, self.unet.config.in_channels, height // self.vae_scale, width // self.vae_scale)

    def randn(self, seed: int, height=512, width=512) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed))
        return torch.randn(self.latent_shape(height, width), generator=g).to(self.device, self.dtype)

    # ---- text -------------------------------------------------------------------------
    @torch.no_grad()
    def embed_text(self, prompt: str) -> torch.Tensor:
        tok = self.tokenizer([prompt], padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt")
        return self.text_encoder(tok.input_ids.to(self.device))[0]

    # ---- alphas ------------------------------------------------------------------------
    def alpha_bar(self, t) -> torch.Tensor:
        t = int(t)
        if t < 0:
            return self.scheduler.final_alpha_cumprod.to(self.device)
        return self.alphas_cumprod[t]

    # ---- sampling ------------------------------------------------------------------------
    def sample(self, prompt: str, latents: torch.Tensor, steps: int = 50, cfg: float = 7.5,
               cond_hook: Callable | None = None, final_hook: Callable | None = None) -> torch.Tensor:
        """DDIM sampling. Hooks get (i, t, latents, eps, alpha_bar_t) and return a new eps.

        cond_hook edits the conditional prediction before classifier-free guidance,
        final_hook edits the guided prediction (Guidance Watermarking)."""
        cond = self.embed_text(prompt)
        uncond = self.embed_text("")
        self.scheduler.set_timesteps(steps, device=self.device)
        z = latents.to(self.device, self.dtype)
        for i, t in enumerate(self.scheduler.timesteps):
            with torch.no_grad():
                eps = self.unet(torch.cat([z, z]), t, encoder_hidden_states=torch.cat([uncond, cond])).sample
                eps_u, eps_c = eps.chunk(2)
            ab = self.alpha_bar(t)
            if cond_hook is not None:
                eps_c = cond_hook(i, t, z, eps_c, ab).to(eps_c.dtype)
            eps = eps_u + cfg * (eps_c - eps_u)
            if final_hook is not None:
                eps = final_hook(i, t, z, eps, ab).to(eps.dtype)
            z = self.scheduler.step(eps, t, z).prev_sample
        return z

    # ---- VAE --------------------------------------------------------------------------------
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents -> image in [0,1], differentiable if z requires grad."""
        x = self.vae.decode(z.to(self.dtype) / self.sf).sample
        return ((x.float() + 1) / 2).clamp(0, 1)

    @torch.no_grad()
    def encode(self, img: np.ndarray, size: tuple[int, int] | None = (512, 512)) -> torch.Tensor:
        """uint8 image -> latents (posterior mean, scaled).

        Detectors resize their input to the generation resolution first (like learned
        decoders resize to 256), so a cropped or rescaled image is mapped back onto the
        native latent grid. size=None keeps the input size (rounded to a multiple of 8)."""
        import torch.nn.functional as F

        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0)
        h, w = x.shape[-2:]
        if size is None:
            H, W = max(64, (h // 8) * 8), max(64, (w // 8) * 8)
        else:
            H, W = size
        if (H, W) != (h, w):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False, antialias=True)
        x = x.to(self.device, self.dtype)
        return self.vae.encode(x).latent_dist.mean * self.sf

    # ---- inversion ----------------------------------------------------------------------------
    @torch.no_grad()
    def invert(self, z0: torch.Tensor, steps: int = 50, prompt: str = "") -> torch.Tensor:
        """Deterministic DDIM inversion z0 -> zT (guidance scale 1, empty prompt by default),
        as in the Tree-Ring and Gaussian Shading detectors. z0 may hold a batch of latents."""
        emb = self.embed_text(prompt).repeat(z0.shape[0], 1, 1)
        self.scheduler.set_timesteps(steps, device=self.device)
        ts = list(reversed(self.scheduler.timesteps.tolist()))  # ascending noise level
        z = z0.to(self.device, self.dtype)
        prev_t = -1
        for t in ts:
            ab_prev = self.alpha_bar(prev_t).float()
            ab_t = self.alpha_bar(t).float()
            # same convention as Tree-Ring's forward_diffusion: eps(z, t) at the target timestep
            eps = self.unet(z, t, encoder_hidden_states=emb).sample.float()
            x0 = (z.float() - (1 - ab_prev).sqrt() * eps) / ab_prev.sqrt()
            z = (ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps).to(self.dtype)
            prev_t = t
        return z

    def to_uint8(self, x: torch.Tensor) -> np.ndarray:
        return (x[0].detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())

    @torch.no_grad()
    def latents_to_uint8(self, z: torch.Tensor) -> np.ndarray:
        return self.to_uint8(self.decode(z))
