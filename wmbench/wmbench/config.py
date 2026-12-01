"""YAML config loading and helpers used by the notebook / CLI."""

from __future__ import annotations

from pathlib import Path

import yaml

from .attacks import build_chains

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chains_for(cfg: dict, preset: str = "full") -> list[list[dict]]:
    return build_chains(cfg["attacks"][preset])


def method_kwargs(cfg: dict, name: str) -> dict:
    return dict((cfg.get("methods", {}).get("kwargs") or {}).get(name) or {})
