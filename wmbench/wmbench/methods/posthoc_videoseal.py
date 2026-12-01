"""Post-hoc learned watermarks through the official VideoSeal code base.

Covers
  * VideoSeal v1.0 (256 bits) and PixelSeal (256 bits) from their model cards
  * TrustMark-Q (100), WAM (32), HiDDeN (48), MBRS (256), CIN (30) through the TorchScript exports
    that VideoSeal uses for its own baseline evaluation (HF: tangtianzhong/img-wm-torchscript),
    with the same strength settings as videoseal/models/baselines.py::build_baseline.

The VideoSeal repo must be cloned (it is not pip-installable on Python 3.12 because of decord):
    git clone https://github.com/facebookresearch/videoseal
and its path given as `repo_dir` (or env WMBENCH_VIDEOSEAL_DIR).
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import numpy as np

from .base import Detection, WatermarkMethod, to_tensor01, to_uint8

TORCHSCRIPT_REPO = "tangtianzhong/img-wm-torchscript"
TORCHSCRIPT_REVISION = "845dc751783db2a03a4b14ea600b0a4a9aba89aa"

CARD_MODELS = {"videoseal": "videoseal_1.0", "pixelseal": "pixelseal"}

# name -> (encoder file, decoder file, class stem in videoseal.models.baselines, scaling_w, img_size, jnd, nbits)
BASELINES = {
    "trustmark": ("trustmark_encoder_q.pt", "trustmark_decoder_q.pt", "Trustmark", 0.95, 256, False, 100),
    "wam": ("wam_encoder.pt", "wam_decoder.pt", "WAM", 2.0, 256, True, 32),
    "hidden": ("hidden_encoder_48b.pt", "hidden_decoder_48b.pt", "Hidden", 0.2, 256, False, 48),
    "mbrs": ("mbrs_256_m256_encoder.pt", "mbrs_256_m256_decoder.pt", "MBRS", 1.0, 256, False, 256),
    "cin": ("cin_nsm_encoder.pt", "cin_nsm_decoder.pt", "CIN", 1.0, 128, False, 30),
}


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _import_videoseal(repo_dir: str | None):
    repo_dir = repo_dir or os.environ.get("WMBENCH_VIDEOSEAL_DIR")
    if not repo_dir or not Path(repo_dir).exists():
        raise RuntimeError("Clone https://github.com/facebookresearch/videoseal and pass repo_dir "
                           "(or set WMBENCH_VIDEOSEAL_DIR)")
    repo_dir = str(Path(repo_dir).resolve())
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    import videoseal  # noqa: F401

    return repo_dir


def _link_ckpt_cache(repo_dir: str, cache_dir: str | None):
    """VideoSeal downloads model-card checkpoints into ./ckpts of the cwd.
    Point that folder at a persistent cache (Drive) so they survive Colab restarts."""
    if not cache_dir:
        return
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    link = Path(repo_dir) / "ckpts"
    if link.is_symlink() or link.exists():
        return
    try:
        link.symlink_to(cache, target_is_directory=True)
    except OSError:
        pass  # e.g. Windows without symlink rights: fall back to repo_dir/ckpts


def download_torchscript_baselines(dest_dir: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(TORCHSCRIPT_REPO, revision=TORCHSCRIPT_REVISION, local_dir=dest_dir)


class VideoSealFamily(WatermarkMethod):
    kind = "posthoc"

    def __init__(self, name: str = "videoseal", repo_dir: str | None = None, ckpt_cache: str | None = None,
                 baseline_dir: str | None = None, device: str | None = None, scaling_w: float | None = None):
        import torch

        self.name = name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        repo_dir = _import_videoseal(repo_dir)
        _link_ckpt_cache(repo_dir, ckpt_cache)

        with _cwd(repo_dir):
            if name in CARD_MODELS:
                import videoseal

                model = videoseal.load(CARD_MODELS[name])
            elif name in BASELINES:
                model = self._build_baseline(name, baseline_dir or ckpt_cache)
            else:
                raise ValueError(f"unknown VideoSeal-family method {name}")
        model.eval().to(self.device)
        if scaling_w is not None:
            model.blender.scaling_w = scaling_w
        self.model = model
        self.nbits = int(model.get_random_msg(1).shape[-1])

    @staticmethod
    def _build_baseline(name, baseline_dir):
        from videoseal.models import baselines as B
        from videoseal.models.videoseal import Videoseal
        from videoseal.modules.jnd import JND

        if not baseline_dir:
            raise RuntimeError("baseline_dir (folder for the TorchScript baselines) is required")
        enc_f, dec_f, cls, scaling_w, img_size, use_jnd, _ = BASELINES[name]
        enc_p, dec_p = Path(baseline_dir) / enc_f, Path(baseline_dir) / dec_f
        if not enc_p.exists():
            download_torchscript_baselines(baseline_dir)
        embedder = getattr(B, f"Baseline{cls}Embedder")(str(enc_p))
        extractor = getattr(B, f"Baseline{cls}Extractor")(str(dec_p))
        attenuation = JND(in_channels=1, out_channels=3, blue=True) if use_jnd else None
        return Videoseal(embedder=embedder, detector=extractor, augmenter=None, attenuation=attenuation,
                         scaling_w=scaling_w, scaling_i=1.0, img_size=img_size, clamp=True,
                         chunk_size=1, step_size=1)

    def embed(self, img: np.ndarray, msg: np.ndarray) -> np.ndarray:
        import torch

        x = to_tensor01(img, self.device)
        m = torch.from_numpy(msg.astype(np.int64)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model.embed(x, msgs=m, is_video=False)
        return to_uint8(out["imgs_w"])

    def logits(self, x):
        """Differentiable message logits for a (B,3,H,W) [0,1] batch (used by guidance)."""
        import torch.nn.functional as F

        size = self.model.img_size
        if x.shape[-2:] != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        preds = self.model.detector(x)
        if preds.dim() == 4:
            preds = preds.mean(dim=(-2, -1))
        return preds[:, 1:]

    def detect(self, img: np.ndarray) -> Detection:
        import torch

        x = to_tensor01(img, self.device)
        with torch.no_grad():
            preds = self.model.detect(x, is_video=False)["preds"]
        if preds.dim() == 4:
            preds = preds.mean(dim=(-2, -1))
        soft = preds[0, 1:].float().cpu().numpy()
        return Detection(bits=soft > 0, soft=soft)
