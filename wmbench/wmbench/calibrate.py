"""Operating-point calibration and paper-claim reproduction, saved per prompt and resumable.

Rows go to <run_root>/calibration/<method>.csv immediately after each prompt, keyed by the
hyper-parameter setting, so a disconnected session continues where it stopped and settings
can be compared across sessions with `calibration_summary`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .attacks import apply_chain
from .utils import append_csv, message_for, psnr, read_csv_keys

# light attacks used by most papers, for a quick robustness read-out while calibrating
CAL_ATTACKS = {
    "jpeg50": [{"name": "jpeg", "q": 50}],
    "crop50": [{"name": "crop", "keep": 0.5, "position": "center"}],
    "blur1": [{"name": "gaussian_blur", "sigma": 1.0}],
    "noise10": [{"name": "gaussian_noise", "sigma": 10}],
}

# Guidance Watermarking's evaluation set (configs/transforms/standard_ssig.yaml)
PAPER_ATTACKS_GUIDANCE = {
    "identity": [],
    "jpeg50": [{"name": "jpeg", "q": 50}],
    "jpeg80": [{"name": "jpeg", "q": 80}],
    "bright+0.2": [{"name": "brightness_add", "delta": 0.2}],
    "contrast2": [{"name": "contrast", "factor": 2.0}],
    # official CenterCrop(factor=0.5) halves each side -> keeps 25% of the area
    "crop50": [{"name": "crop", "keep": 0.25, "position": "center"}],
}

CAL_FIELDS = ["setting", "prompt_idx", "attack", "psnr", "bit_acc", "msg_acc", "score"]

# Bump when a method's generation changes, so resumable files never mix old and new rows.
# guidance_vs v2: center-crop augmentation fixed to the official side-ratio semantics (25% area).
CAL_VERSION = {"guidance_vs": "v2", "guidance_vs_repro": "v2"}


def _cal_path(run_root, name: str) -> Path:
    v = CAL_VERSION.get(name)
    return Path(run_root) / "calibration" / (f"{name}_{v}.csv" if v else f"{name}.csv")


def _setting_key(kw: dict) -> str:
    return json.dumps(kw, sort_keys=True)


def calibrate(name: str, prompts: list[str], run_root, paths: dict, base_kwargs: dict | None = None,
              attacks: dict | None = None, seed0: int = 1000, **kw) -> pd.DataFrame:
    """Generate with one hyper-parameter setting (`kw`) and record PSNR vs the unwatermarked image,
    clean bit/message accuracy and accuracy after `attacks`. Returns that setting's per-attack means."""
    from .methods import build_method

    attacks = CAL_ATTACKS if attacks is None else attacks
    path = _cal_path(run_root, name)
    key = _setting_key(kw)
    done = {int(i) for s, i in read_csv_keys(path, ["setting", "prompt_idx"]) if s == key}
    todo = [i for i in range(len(prompts)) if i not in done]
    if todo:
        m = build_method(name, paths, **{**(base_kwargs or {}), **kw})
        try:
            for i in todo:
                msg = message_for(f"cal{i}", m.nbits) if m.nbits else None
                wm, clean = m.generate(prompts[i], seed0 + i, msg)
                p = psnr(clean, wm)
                rows = []
                for an, chain in {"clean": [], **attacks}.items():
                    d = m.detect(apply_chain(wm, chain, f"cal{i}"))
                    r = {"setting": key, "prompt_idx": i, "attack": an, "psnr": p, "score": d.score}
                    if msg is not None:
                        r["bit_acc"] = float((d.bits == msg).mean())
                        r["msg_acc"] = float((d.bits == msg).all())
                    rows.append(r)
                append_csv(path, rows, CAL_FIELDS)  # one prompt = one write, committed immediately
        finally:
            del m
            _free_cuda()
    summ = calibration_summary(run_root, name)
    return summ[summ.setting == key] if len(summ) else summ


def calibration_summary(run_root, name: str) -> pd.DataFrame:
    """Mean over prompts for every setting tried so far (rows: setting x attack)."""
    path = _cal_path(run_root, name)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, on_bad_lines="skip")
    g = df.groupby(["setting", "attack"])
    out = g.agg(n=("prompt_idx", "nunique"), psnr=("psnr", "mean"), psnr_std=("psnr", "std"),
                bit_acc=("bit_acc", "mean"), msg_acc=("msg_acc", "mean"), score=("score", "mean")).reset_index()
    return out


def calibration_table(run_root, name: str, metric: str = "bit_acc") -> pd.DataFrame:
    """One row per setting: PSNR, clean metric and metric under each calibration attack."""
    s = calibration_summary(run_root, name)
    if not len(s):
        return s
    piv = s.pivot_table(index="setting", columns="attack", values=metric)
    clean = s[s.attack == "clean"].set_index("setting")
    piv.insert(0, "psnr", clean["psnr"])
    piv.insert(1, "n", clean["n"])
    if metric == "bit_acc" and "msg_acc" in clean:
        piv.insert(2, "clean_msg_acc", clean["msg_acc"])
    return piv.round(3)


def reproduce_guidance_claim(prompts: list[str], run_root, paths: dict, base_kwargs: dict | None = None,
                             attacks: dict | None = None, seed0: int = 2000, **kw) -> pd.DataFrame:
    """Guidance Watermarking's main claim: under attacks, G-VS (guided generation) decodes better
    than post-hoc VideoSeal embedded into the unwatermarked image from the same prompt and seed."""
    from .methods import build_method

    attacks = PAPER_ATTACKS_GUIDANCE if attacks is None else attacks
    path = _cal_path(run_root, "guidance_vs_repro")
    fields = ["setting", "prompt_idx", "variant", "attack", "psnr", "bit_acc"]
    key = _setting_key(kw)
    done = {int(i) for s, i in read_csv_keys(path, ["setting", "prompt_idx"]) if s == key}
    todo = [i for i in range(len(prompts)) if i not in done]
    if todo:
        g = build_method("guidance_vs", paths, **{**(base_kwargs or {}), **kw})
        try:
            for i in todo:
                msg = message_for(f"rep{i}", g.nbits)
                g_img, clean = g.generate(prompts[i], seed0 + i, msg)
                v_img = g.decoder.embed(clean, msg)  # post-hoc VideoSeal with the same model
                rows = []
                for an, chain in attacks.items():
                    for variant, img in (("G-VS", g_img), ("VS", v_img)):
                        d = g.decoder.detect(apply_chain(img, chain, f"rep{i}"))
                        rows.append({"setting": key, "prompt_idx": i, "variant": variant, "attack": an,
                                     "psnr": psnr(clean, img), "bit_acc": float((d.bits == msg).mean())})
                append_csv(path, rows, fields)
        finally:
            del g
            _free_cuda()
    df = pd.read_csv(path, on_bad_lines="skip")
    df = df[df.setting == key]
    table = df.pivot_table(index="attack", columns="variant", values="bit_acc")
    table.loc["MEAN"] = table.mean()
    table.loc["PSNR"] = df.groupby("variant")["psnr"].mean()
    return table.round(3)


def _free_cuda():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
