"""Method registry. Heavy dependencies are imported lazily per method."""

from __future__ import annotations

from .base import Detection, WatermarkMethod

POSTHOC = ["videoseal", "pixelseal", "trustmark", "wam", "hidden", "mbrs", "cin", "dwtdct"]
GENERATIVE = ["treering", "gaussian_shading", "guidance_vs"]


def build_method(name: str, paths: dict | None = None, **kwargs) -> WatermarkMethod:
    """Instantiate a method by name.

    paths: {"videoseal_repo", "videoseal_cache", "baseline_dir"} as needed.
    kwargs are forwarded to the method constructor (e.g. steps=25, eta=80).
    """
    paths = paths or {}
    if name in ("videoseal", "pixelseal", "trustmark", "wam", "hidden", "mbrs", "cin"):
        from .posthoc_videoseal import VideoSealFamily

        return VideoSealFamily(name, repo_dir=paths.get("videoseal_repo"), ckpt_cache=paths.get("videoseal_cache"),
                               baseline_dir=paths.get("baseline_dir"), **kwargs)
    if name == "dwtdct":
        from .dwtdct import DwtDct

        return DwtDct(**kwargs)
    if name == "treering":
        from .treering import TreeRing

        return TreeRing(**kwargs)
    if name == "gaussian_shading":
        from .gaussian_shading import GaussianShading

        return GaussianShading(**kwargs)
    if name == "guidance_vs":
        from .guidance import GuidanceWM

        return GuidanceWM(videoseal_repo=paths.get("videoseal_repo"), videoseal_cache=paths.get("videoseal_cache"),
                          **kwargs)
    raise ValueError(f"unknown method {name}; known: {POSTHOC + GENERATIVE}")


__all__ = ["Detection", "WatermarkMethod", "build_method", "POSTHOC", "GENERATIVE"]
