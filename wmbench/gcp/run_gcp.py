"""Remaining crop300 detections on a GCP spot VM (one L4): rest of P1, P3, P2 and, if switched on, negpool.

    python gcp/run_gcp.py --root <work dir> plan        # what is left; CPU only, runs anywhere
    python gcp/run_gcp.py --root /opt/wm/data selftest     # GPU: speed per batch size, batch == single
    python gcp/run_gcp.py --root /opt/wm/data run          # every job below; resumable, safe to kill

Jobs, in order. Each skips (image, chain) pairs already in results_crop/<method>.csv, so a spot
preemption only loses the rows of the last minute.
  gs_p1    Gaussian Shading: 8 same-area shapes + 14 one-axis shifts (rest of P1)
  gvs_p3   Guidance-VS: the same 22 chains (VideoSeal decoder, minutes)
  posthoc  exp1: the 8 post-hoc methods x the 14 one-axis shifts on their 500 watermarked images
           -> runs/exp1/results_dirshift/ (minutes; only once data_exp1.tar is unpacked)
  p2       Tree-Ring and Gaussian Shading: every crop_study chain. Blocks of --block images alternate
           between the two methods, so whenever the run stops both have the same images done.
           fill=cover chains need neg/<method>/ (the unwatermarked counterparts); until that folder is
           complete they are left out, and they are caught up as soon as it is (gs://<bucket>/extra/
           is pulled into runs/crop300/ before every block).
  negpool  only with instance metadata wm-negpool=1: identity on the COCO images of
           results_negpool/guidance_vs.csv, i.e. the same negatives as Guidance-VS.
  sync     exp1, after P2: SyncSeal in front of the 8 post-hoc decoders on Exp D's 25 chains
           (preprocess.run_sync_study; 150 + 150 images, DWT-DCT 60 + 60) -> runs/exp1/results_preprocess_sync/
           (only once data_sync.tar is unpacked: the SyncSeal TorchScript model and the 150 exp1 covers)

Spending: vm_main.sh adds 30 s to <state>/usage_seconds every 30 s; spent = hours x wm-rate-usd.
Between blocks the runner exits with 3 once spent >= wm-budget-usd, with 4 if wm-stop=1.
Exit 0 = all done, 2 = selftest failed, 5 = only fill=cover chains left and neg/ missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from run_local import EXP_D_METHODS, SHAPE_CHAINS, Env  # noqa: E402

EXP = "crop300"
DIRSHIFT = ([[{"name": "shift", "dx": d, "dy": 0}] for d in (1, 2, 4, 8, 16, 32, 64)] +
            [[{"name": "shift", "dx": 0, "dy": d}] for d in (1, 2, 4, 8, 16, 32, 64)])
P1 = SHAPE_CHAINS + DIRSHIFT  # P1 (Tree-Ring, GS) and P3 (Guidance-VS)
INVERSION = ("treering", "gaussian_shading")
POSTHOC_DIR = "results_dirshift"  # exp1: the 8 post-hoc methods x DIRSHIFT, watermarked images only
SYNC_DIR = "results_preprocess_sync"  # exp1: SyncSeal before the 8 post-hoc decoders (Exp D chains)
SYNC_MODEL = Path("cache") / "syncseal" / "syncmodel.jit.pt"
KEY = ["image_id", "is_wm", "attack"]
EXIT_DONE, EXIT_SELFTEST, EXIT_BUDGET, EXIT_STOP, EXIT_WAIT_NEG = 0, 2, 3, 4, 5


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*a) -> None:
    print(now(), *a, flush=True)


def blocks(seq: list, n: int) -> list[list]:
    return [seq[i:i + n] for i in range(0, len(seq), n)]


# ---------------------------------------------------------------------------
# work accounting (no GPU)
# ---------------------------------------------------------------------------

def needs_cover(chain: list[dict]) -> bool:
    return any(s.get("fill") == "cover" for s in chain)


def p2_chains(env: Env) -> tuple[list, list]:
    """crop_study chains without / with fill=cover."""
    from wmbench.config import chains_for

    chains = chains_for(env.cfg, "crop_study")
    return [c for c in chains if not needs_cover(c)], [c for c in chains if needs_cover(c)]


def meta_ids(env: Env, method: str) -> list[str]:
    from wmbench.utils import read_jsonl

    return [r["id"] for r in read_jsonl(env.run / "meta" / f"{method}.jsonl")]


def read_rows(path: Path) -> tuple[set, int]:
    """(keys of every row, number of rows with an error) of a results CSV."""
    if not path.exists():
        return set(), 0
    keys, errors = set(), 0
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys.add((r["image_id"], r["is_wm"], r["attack"]))
            errors += bool(r.get("error"))
    return keys, errors


def missing(done: set, chains: list, ids: list[str], is_wm: str = "1") -> list[tuple[str, str]]:
    from wmbench.attacks import chain_name

    names = [chain_name(c) for c in chains]
    return [(i, n) for i in ids for n in names if (i, is_wm, n) not in done]


def neg_ready(env: Env, method: str, ids: list[str]) -> bool:
    d = env.run / "neg" / method
    return all((d / f"{i}.png").exists() for i in ids)


def negpool_ids(env: Env) -> list[str]:
    p = env.run / "results_negpool" / "guidance_vs.csv"
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(dict.fromkeys(r["image_id"] for r in csv.DictReader(f) if r["attack"] == "identity"))


def exp1_ids(env: Env) -> dict[str, list[str]] | None:
    """{post-hoc method: watermarked image ids} of exp1, or None while data_exp1.tar is not on disk."""
    from wmbench.utils import read_jsonl

    run1 = env.root / "runs" / "exp1"
    if not all((run1 / "meta" / f"{m}.jsonl").exists() for m in EXP_D_METHODS):
        return None
    return {m: [r["id"] for r in read_jsonl(run1 / "meta" / f"{m}.jsonl")] for m in EXP_D_METHODS}


def posthoc_left(env: Env, ids: dict | None = None) -> int | None:
    ids = ids or exp1_ids(env)
    if ids is None:
        return None
    run1 = env.root / "runs" / "exp1"
    return sum(len(missing(read_rows(run1 / POSTHOC_DIR / f"{m}.csv")[0], DIRSHIFT, v)) for m, v in ids.items())


def sync_limit(method: str) -> int:
    """Images per class of the SyncSeal study, as in Exp D."""
    return 60 if method == "dwtdct" else 150


def sync_ready(env: Env) -> bool:
    run1 = env.root / "runs" / "exp1"
    return ((env.root / SYNC_MODEL).exists() and any((run1 / "data" / "covers").glob("*.png"))
            and exp1_ids(env) is not None)


def sync_missing(env: Env, method: str) -> int:
    """(policy, image, chain) rows of `method` the SyncSeal study still has to write."""
    from wmbench.attacks import chain_name
    from wmbench.preprocess import PREPROCESS_CHAINS, SYNC_POLICIES_NEG, SYNC_POLICIES_WM
    from wmbench.utils import read_csv_keys

    run1 = env.root / "runs" / "exp1"
    lim = sync_limit(method)
    done = read_csv_keys(run1 / SYNC_DIR / f"{method}.csv", ["policy", "image_id", "is_wm", "attack"])
    names = [chain_name(c) for c in PREPROCESS_CHAINS]
    wm = [p.stem for p in sorted((run1 / "wm" / method).glob("*.png"))[:lim]]
    neg = [p.stem for p in sorted((run1 / "data" / "covers").glob("*.png"))[:lim]]
    return (sum((p, i, "1", n) not in done for i in wm for n in names for p in SYNC_POLICIES_WM)
            + sum((p, i, "0", n) not in done for i in neg for n in names for p in SYNC_POLICIES_NEG))


def sync_left(env: Env) -> int | None:
    """Rows the SyncSeal study still has to write, or None while data_sync.tar is not on disk."""
    return sum(sync_missing(env, m) for m in EXP_D_METHODS) if sync_ready(env) else None


def work(env: Env, negpool: bool = False) -> dict:
    """Remaining detections per job, P2 images with every non-cover chain done, error rows."""
    main, cover = p2_chains(env)
    out = {"remaining": {}, "p2_images_done": {}, "error_rows": {}}
    ph = posthoc_left(env)
    if ph is not None:
        out["remaining"]["posthoc_dirshift"] = ph
    sl = sync_left(env)
    if sl is not None:
        out["remaining"]["sync"] = sl
    for m in ("gaussian_shading", "guidance_vs", "treering"):
        done, err = read_rows(env.run / "results_crop" / f"{m}.csv")
        ids = meta_ids(env, m)
        out["error_rows"][m] = err
        if m in ("gaussian_shading", "guidance_vs"):
            out["remaining"]["gs_p1" if m == "gaussian_shading" else "gvs_p3"] = len(missing(done, P1, ids))
        if m in INVERSION:
            miss = missing(done, main, ids)
            out["remaining"][f"p2_{m}"] = len(miss)
            out["remaining"][f"p2_cover_{m}"] = len(missing(done, cover, ids))
            out["p2_images_done"][m] = len(ids) - len({i for i, _ in miss})
    if negpool:
        nid = negpool_ids(env)
        for m in INVERSION:
            done, _ = read_rows(env.run / "results_negpool" / f"{m}.csv")
            out["remaining"][f"negpool_{m}"] = len(missing(done, [[]], nid, is_wm="0"))
    return out


def inversion_left(w: dict) -> int:
    return sum(v for k, v in w["remaining"].items() if k not in ("gvs_p3", "posthoc_dirshift", "sync"))


# ---------------------------------------------------------------------------
# VM side: metadata, state files, progress
# ---------------------------------------------------------------------------

class Control:
    """Instance metadata, changeable while the VM runs (gcloud compute instances add-metadata ...).
    Off GCE the command-line values are used."""

    URL = "http://metadata.google.internal/computeMetadata/v1/instance/attributes/"

    def __init__(self, a):
        self.a = a
        self.on_gce = self._get("wm-bucket") is not None

    def _get(self, key: str) -> str | None:
        try:
            req = urllib.request.Request(self.URL + key, headers={"Metadata-Flavor": "Google"})
            with urllib.request.urlopen(req, timeout=3) as r:
                return r.read().decode().strip()
        except Exception:
            return None

    def value(self, key: str, default):
        v = self._get(key) if self.on_gce else None
        return default if v in (None, "") else v

    @property
    def budget(self) -> float:
        return float(self.value("wm-budget-usd", self.a.budget))

    @property
    def rate(self) -> float:
        return float(self.value("wm-rate-usd", self.a.rate))

    @property
    def negpool(self) -> bool:
        return self.value("wm-negpool", "0") == "1"

    @property
    def stop(self) -> bool:
        return self.value("wm-stop", "0") == "1"

    @property
    def bucket(self) -> str:
        return self.value("wm-bucket", "")


class State:
    def __init__(self, path: Path):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)

    def hours(self) -> float:
        try:
            return int((self.dir / "usage_seconds").read_text().strip() or 0) / 3600
        except (OSError, ValueError):
            return 0.0

    def beat(self) -> None:
        (self.dir / "heartbeat").touch()

    def write_json(self, name: str, obj) -> None:
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / name)

    def read_json(self, name: str):
        try:
            return json.loads((self.dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


class Progress:
    """state/progress.json after every block: what is left, speed, money spent and projected."""

    def __init__(self, env: Env, state: State, ctl: Control):
        self.env, self.state, self.ctl = env, state, ctl
        self.info: dict = {}
        self.t0 = self.rows0 = None

    def rows(self) -> int:
        """Tree-Ring / GS rows written so far (speed from rows written, so adding a job mid-run is fine)."""
        n = 0
        for d in ("results_crop", "results_negpool"):
            for m in INVERSION:
                p = self.env.run / d / f"{m}.csv"
                if p.exists():
                    with open(p, "rb") as f:
                        n += max(sum(1 for _ in f) - 1, 0)
        return n

    def start_clock(self) -> None:
        self.t0, self.rows0 = time.time(), self.rows()

    def update(self, phase: str, status: str = "running") -> dict:
        w = work(self.env, self.ctl.negpool)
        left = inversion_left(w)
        per_h = None
        if self.t0 is not None and time.time() - self.t0 > 600:
            done = self.rows() - self.rows0
            per_h = done / ((time.time() - self.t0) / 3600) if done > 0 else None
        rate, spent = self.ctl.rate, self.state.hours() * self.ctl.rate
        eta = left / per_h if per_h else None
        doc = {"updated": now(), "status": status, "phase": phase, **self.info, **w,
               "inversion_left": left, "det_per_hour": round(per_h) if per_h else None,
               "eta_hours": round(eta, 1) if eta is not None else None,
               "vm_hours": round(self.state.hours(), 2), "spent_usd": round(spent, 2),
               "budget_usd": self.ctl.budget, "rate_usd_h": rate,
               "est_total_usd": round(spent + eta * rate, 2) if eta is not None else None}
        self.state.write_json("progress.json", doc)
        log(f"[{phase}] {status}: left {left}, {doc['det_per_hour']}/h, eta {doc['eta_hours']} h, "
            f"spent ${doc['spent_usd']} of ${doc['budget_usd']}, projected ${doc['est_total_usd']}")
        return doc


class Stop(Exception):
    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code = code


def versions() -> dict:
    import diffusers
    import numpy
    import torch
    import transformers

    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        drv = ""
    return {"gpu": torch.cuda.get_device_name(0), "driver": drv, "torch": torch.__version__,
            "cuda": torch.version.cuda, "diffusers": diffusers.__version__,
            "transformers": transformers.__version__, "numpy": numpy.__version__}


def pull_extra(ctl: Control, env: Env) -> None:
    """gs://<bucket>/extra/ -> runs/crop300/ (e.g. extra/neg/<method>/*.png uploaded later)."""
    if not ctl.bucket:
        return
    try:
        subprocess.run(["gcloud", "storage", "rsync", "--recursive", f"gs://{ctl.bucket}/extra", str(env.run)],
                       capture_output=True, timeout=1800)
    except Exception as e:
        log(f"pull_extra: {e}")


def ensure_coco(env: Env) -> Path:
    import zipfile

    from wmbench.data import COCO_VAL_URL

    d = env.cache / "coco" / "val2017"
    if d.exists() and sum(1 for _ in d.glob("*.jpg")) >= 5000:
        return d
    z = env.cache / "coco" / "val2017.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    if not (z.exists() and zipfile.is_zipfile(z)):  # a preemption mid-download leaves a truncated file
        log(f"downloading {COCO_VAL_URL}")
        tmp = z.with_suffix(".part")
        urllib.request.urlretrieve(COCO_VAL_URL, tmp)
        os.replace(tmp, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(z.parent)
    return d


# ---------------------------------------------------------------------------
# GPU jobs
# ---------------------------------------------------------------------------

def selftest(env: Env, methods: list, batches=(4, 8, 16), n_ids: int = 8) -> dict:
    """8 images x (identity, 8 px shift): seconds per detection for each batch size, batched vs
    one-at-a-time decoding, and one-at-a-time decoding vs the rows computed earlier (Colab / RTX 2060)."""
    import numpy as np
    import pandas as pd
    import torch

    from wmbench.attacks import AttackContext, apply_chain, chain_name
    from wmbench.data import list_images
    from wmbench.pipeline import _score_row
    from wmbench.utils import load_rgb, read_jsonl, str_to_bits

    chains = [[], [{"name": "shift", "dx": 8, "dy": 0}]]
    out = {"time": now(), **versions(), "ok": True, "batch": {}, "methods": {}}
    for m in methods:
        meta = read_jsonl(env.run / "meta" / f"{m.name}.jsonl")[:n_ids]
        ctx = AttackContext(donor_paths=list_images(env.run / "data" / "donors"))
        keys, imgs, msgs = [], [], []
        for r in meta:
            img = load_rgb(env.run / "wm" / m.name / f"{r['id']}.png")
            for ch in chains:
                keys.append((r["id"], chain_name(ch)))
                imgs.append(apply_chain(img, ch, r["id"], ctx))
                msgs.append(str_to_bits(r["msg"]) if r.get("msg") else None)

        def timed(fn):
            torch.cuda.synchronize()
            t0 = time.time()
            res = fn()
            torch.cuda.synchronize()
            return res, (time.time() - t0) / len(imgs)

        m.detect(imgs[0])  # warm-up
        single, t1 = timed(lambda: [m.detect(x) for x in imgs])
        rows1 = [_score_row(d, g) for d, g in zip(single, msgs)]
        prev = pd.read_csv(env.run / "results_crop" / f"{m.name}.csv", dtype={"image_id": str})
        ident = prev[prev.attack == "identity"]
        tr = m.name == "treering"
        # Tree-Ring tolerance in units of the identity gap between watermarked and clean medians
        scale = float(ident[ident.is_wm == 1].score.median() - ident[ident.is_wm == 0].score.median()) if tr else 1.0

        def compare(rows_a, rows_b, dets_a=None, dets_b=None, tol=0.01):
            if tr:
                d = max(abs(float(a["score"]) - float(b["score"])) for a, b in zip(rows_a, rows_b))
                return {"max_abs_dscore": round(d, 4), "scale": round(scale, 3), "ok": d <= tol * scale}
            dacc = max(abs(float(a["bit_acc"]) - float(b["bit_acc"])) for a, b in zip(rows_a, rows_b))
            rep = {"max_dbit_acc": round(dacc, 4), "ok": dacc <= 2 * tol}
            if dets_a is not None:
                agree = min(float(np.mean(x.bits == y.bits)) for x, y in zip(dets_a, dets_b))
                rep.update(min_bit_agreement=round(agree, 4), ok=rep["ok"] and agree >= 1 - 2 * tol)
            return rep

        rep = {"sec_per_det": {"1": round(t1, 3)}, "batch_vs_single": {}}
        good = [1]
        for B in batches:
            dets, tb = timed(lambda: [d for k in range(0, len(imgs), B) for d in m.detect_batch(imgs[k:k + B])])
            agree = compare(rows1, [_score_row(d, g) for d, g in zip(dets, msgs)], single, dets)
            rep["sec_per_det"][str(B)], rep["batch_vs_single"][str(B)] = round(tb, 3), agree
            if agree["ok"]:
                good.append(B)
        w = prev[prev.is_wm == 1].drop_duplicates(["image_id", "attack"]).set_index(["image_id", "attack"])
        ref = [w.loc[k] for k in keys if k in w.index]
        have = [r for k, r in zip(keys, rows1) if k in w.index]
        rep["single_vs_earlier"] = {"n": len(ref), **(compare(have, ref, tol=0.05) if ref else {"ok": False})}
        best = min(good, key=lambda b: rep["sec_per_det"][str(b)])
        out["batch"][m.name] = best if rep["sec_per_det"][str(best)] <= 0.95 * t1 else 1
        out["methods"][m.name] = rep
        out["ok"] = out["ok"] and rep["single_vs_earlier"]["ok"]
        log(m.name, json.dumps(rep))
    return out


def run_negpool(env: Env, m, ids: list[str], batch: int, gate) -> int:
    """Identity negatives on COCO images, exactly as pipeline.detect_pool (512 center square,
    message_for(id) as reference message), but for a fixed id list and batched. Returns #images to do."""
    from wmbench.pipeline import RESULT_FIELDS, _detect_into
    from wmbench.utils import RowBuffer, append_csv, center_square_resize, load_rgb, message_for

    res = env.run / "results_negpool" / f"{m.name}.csv"
    done, _ = read_rows(res)
    todo = [i for i, _ in missing(done, [[]], ids, is_wm="0")]
    if not todo:
        return 0
    coco = ensure_coco(env)
    for chunk in blocks(todo, 200):
        gate()
        with RowBuffer(lambda rows: append_csv(res, rows, RESULT_FIELDS), 500, 60) as buf:
            for sub in blocks(chunk, max(batch, 1)):
                pending = []
                for iid in sub:
                    row = {"method": m.name, "image_id": iid, "is_wm": 0, "attack": "identity",
                           "family": "identity", "n_ops": 0, "error": ""}
                    try:
                        img = center_square_resize(load_rgb(coco / f"{iid}.jpg"), 512)
                    except Exception as e:
                        row["error"] = f"{type(e).__name__}: {e}"[:200]
                        buf.add(row)
                        continue
                    row["height"], row["width"] = img.shape[:2]
                    pending.append((row, img, message_for(iid, m.nbits) if m.nbits else None))
                if pending:
                    _detect_into(m, pending, buf)
    return len(todo)


def run_posthoc_dirshift(env: Env, gate, prog) -> None:
    """exp1: 8 post-hoc methods x 14 one-axis shifts on their watermarked images (detection only).
    One trial decode per method first, so a method that cannot run (missing package or checkpoint)
    is skipped instead of filling its CSV with error rows."""
    import torch

    from wmbench import pipeline
    from wmbench.methods import build_method
    from wmbench.utils import load_rgb

    env1 = Env(str(env.root), "exp1", None)
    out = env1.run / POSTHOC_DIR
    for name, ids in (exp1_ids(env) or {}).items():
        if not missing(read_rows(out / f"{name}.csv")[0], DIRSHIFT, ids):
            continue
        gate()
        try:
            m = build_method(name, env1.paths, **env1.kwargs(name))
            m.detect(load_rgb(env1.run / "wm" / name / f"{ids[0]}.png"))
        except Exception as e:
            log(f"posthoc_dirshift {name}: skipped ({type(e).__name__}: {e})"[:300])
            continue
        pipeline.attack_detect(m, env1.run, DIRSHIFT, include_neg=False, results_dir=out)
        del m
        torch.cuda.empty_cache()
        prog.update(f"posthoc_dirshift {name}")


def run_sync(env: Env, gate, prog) -> None:
    """exp1: SyncSeal in front of the 8 post-hoc decoders on Exp D's chains (preprocess.run_sync_study).
    One trial decode per method first, as in run_posthoc_dirshift; `gate` runs before every image."""
    import torch

    from wmbench.methods import build_method
    from wmbench.preprocess import run_sync_study
    from wmbench.syncseal import SyncSeal
    from wmbench.utils import load_rgb

    env1 = Env(str(env.root), "exp1", None)
    ids = exp1_ids(env) or {}
    sync = None
    for name in EXP_D_METHODS:
        if name not in ids or not sync_missing(env, name):
            continue
        gate()
        try:
            sync = sync or SyncSeal(env.root / SYNC_MODEL)
            m = build_method(name, env1.paths, **env1.kwargs(name))
            m.detect(load_rgb(env1.run / "wm" / name / f"{ids[name][0]}.png"))
        except Exception as e:
            log(f"sync {name}: skipped ({type(e).__name__}: {e})"[:300])
            continue
        lim = sync_limit(name)
        run_sync_study(m, env1.run, sync, limit=lim, neg_limit=lim, out_subdir=SYNC_DIR, on_image=gate)
        del m
        torch.cuda.empty_cache()
        prog.update(f"sync {name}")


def cmd_run(env: Env, a) -> int:
    state, ctl = State(a.state), Control(a)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # preemption: flush rows, then exit
    import torch

    from wmbench import pipeline
    from wmbench.methods import build_method

    prog = Progress(env, state, ctl)
    prog.info = versions()
    state.beat()
    prog.update("load models")
    tr = build_method("treering", env.paths, **env.kwargs("treering"))
    gs = build_method("gaussian_shading", env.paths, **env.kwargs("gaussian_shading"))
    st = state.read_json("selftest.json")
    if not st or st.get("gpu") != prog.info["gpu"]:
        state.beat()
        prog.update("selftest")
        st = selftest(env, [tr, gs])
        state.write_json("selftest.json", st)
    if not st["ok"]:
        prog.update("selftest", status="selftest_failed")
        return EXIT_SELFTEST
    B = st["batch"]
    prog.info["batch"] = B
    out = env.run / "results_crop"
    prog.start_clock()

    def gate():
        state.beat()
        if ctl.stop:
            raise Stop(EXIT_STOP, "stopped")
        if state.hours() * ctl.rate >= ctl.budget:
            raise Stop(EXIT_BUDGET, "budget")

    def detect(m, chains, ids):
        pipeline.attack_detect(m, env.run, chains, include_neg=False, results_dir=out, ids=ids, batch=B[m.name])

    def left(m, chains, ids):
        return missing(read_rows(out / f"{m}.csv")[0], chains, ids)

    negpool_failed = []

    def negpool_if_on():
        if ctl.negpool and not negpool_failed:
            nid = negpool_ids(env)
            for m in (tr, gs):
                try:
                    if run_negpool(env, m, nid, B[m.name], gate):
                        prog.update(f"negpool {m.name}")
                except Stop:
                    raise
                except Exception as e:  # e.g. the COCO download: log it and keep P2 going
                    log(f"negpool {m.name} failed: {type(e).__name__}: {e}")
                    negpool_failed.append(m.name)
                    return

    try:
        # 1. rest of P1 (Gaussian Shading)
        for blk in blocks(meta_ids(env, gs.name), a.block):
            if left(gs.name, P1, blk):
                gate()
                detect(gs, P1, blk)
                prog.update(f"gs_p1 {blk[0]}-{blk[-1]}")
        # 2. P3 (Guidance-VS, VideoSeal decoder)
        if left("guidance_vs", P1, meta_ids(env, "guidance_vs")):
            gate()
            gvs = build_method("guidance_vs", env.paths, **env.kwargs("guidance_vs"))
            tr.sd.vae.disable_gradient_checkpointing()  # set by GuidanceWM on the shared backbone
            pipeline.attack_detect(gvs, env.run, P1, include_neg=False, results_dir=out)
            del gvs
            torch.cuda.empty_cache()
            prog.update("gvs_p3")
        # 2b. exp1 post-hoc direction shifts (minutes), once data_exp1.tar is on disk
        if posthoc_left(env):
            run_posthoc_dirshift(env, gate, prog)
        # 3. P2 in alternating blocks (+ negpool as soon as it is switched on)
        main, cover = p2_chains(env)
        ids = {m.name: meta_ids(env, m.name) for m in (tr, gs)}
        for k in range(0, max(len(v) for v in ids.values()), a.block):
            gate()
            negpool_if_on()
            pull_extra(ctl, env)
            for m in (tr, gs):
                blk = ids[m.name][k:k + a.block]
                if cover and neg_ready(env, m.name, ids[m.name]) and left(m.name, cover, ids[m.name][:k + a.block]):
                    detect(m, cover, ids[m.name][:k + a.block])  # this block + catch-up of earlier ones
                if blk and left(m.name, main, blk):
                    detect(m, main, blk)
                prog.update(f"p2 {m.name} {blk[0] if blk else ''}-{blk[-1] if blk else ''}")
                gate()
        negpool_if_on()
        pull_extra(ctl, env)
        for m in (tr, gs):
            if cover and neg_ready(env, m.name, ids[m.name]) and left(m.name, cover, ids[m.name]):
                gate()
                detect(m, cover, ids[m.name])
        # 4. exp1 blind synchronization (SyncSeal), once data_sync.tar is on disk
        if sync_left(env):
            try:
                run_sync(env, gate, prog)
            except Stop:
                raise
            except Exception as e:  # rows written so far stay; the run still ends normally
                log(f"sync failed: {type(e).__name__}: {e}"[:300])
        w = prog.update("end")
        if any(w["remaining"][f"p2_cover_{m}"] for m in INVERSION):
            prog.update("end", status="wait_neg")
            return EXIT_WAIT_NEG
        neg_left = sum(v for k, v in w["remaining"].items() if k.startswith("negpool"))
        prog.update("end", status=f"done (negpool incomplete: {neg_left} left)" if neg_left else "done")
        return EXIT_DONE
    except Stop as s:
        prog.update("stop", status=str(s))
        return s.code


def cmd_selftest(env: Env, a) -> int:
    from wmbench.methods import build_method

    state = State(a.state)
    ms = [build_method(n, env.paths, **env.kwargs(n)) for n in INVERSION]
    st = selftest(env, ms)
    state.write_json("selftest.json", st)
    print(json.dumps(st, indent=1))
    return 0 if st["ok"] else EXIT_SELFTEST


def cmd_plan(env: Env, a) -> int:
    from wmbench.attacks import chain_name
    from wmbench.data import list_images

    main, cover = p2_chains(env)
    print(f"crop_study: {len(main) + len(cover)} chains; fill=cover: {[chain_name(c) for c in cover]}")
    for m in ("treering", "gaussian_shading", "guidance_vs"):
        ids = meta_ids(env, m)
        wm = sum((env.run / "wm" / m / f"{i}.png").exists() for i in ids)
        neg = sum((env.run / "neg" / m / f"{i}.png").exists() for i in ids)
        print(f"{m:17s} meta {len(ids)}  wm images {wm}  neg images {neg}")
    same = meta_ids(env, "treering") == meta_ids(env, "gaussian_shading")
    print(f"Tree-Ring and GS share the same image ids in the same order: {same}")
    print(f"donors: {len(list_images(env.run / 'data' / 'donors'))}  negpool ids (Guidance-VS): {len(negpool_ids(env))}")
    w = work(env, negpool=True)
    print("\nremaining detections:")
    for k, v in w["remaining"].items():
        print(f"  {k:28s} {v:7d}")
    print(f"P2 images with every non-cover chain done: {w['p2_images_done']}")
    print(f"error rows so far: {w['error_rows']}")
    base = inversion_left(w) - sum(v for k, v in w["remaining"].items() if k.startswith("negpool"))
    for label, n in (("without negpool", base), ("with negpool", inversion_left(w))):
        h = n * a.sec_per_det / 3600
        print(f"{label:16s}: {n} inversion detections = {h:.1f} h at {a.sec_per_det} s = ${h * a.rate:.2f} at ${a.rate}/h")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("WMBENCH_ROOT", str(HERE.parent.parent / "work")))
    ap.add_argument("--state", default=None, help="state folder (default <root>/gcp_state)")
    ap.add_argument("--block", type=int, default=5, help="P2 images per block, alternating Tree-Ring / GS")
    ap.add_argument("--budget", type=float, default=13.0, help="USD (metadata wm-budget-usd wins on GCE)")
    ap.add_argument("--rate", type=float, default=0.32, help="USD per VM hour (metadata wm-rate-usd wins on GCE)")
    ap.add_argument("--sec-per-det", type=float, default=2.5, help="plan: assumed seconds per TR/GS detection")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("plan", "selftest", "run"):
        sub.add_parser(c)
    a = ap.parse_args(argv)
    a.state = a.state or str(Path(a.root) / "gcp_state")
    env = Env(a.root, EXP, None)
    return {"plan": cmd_plan, "selftest": cmd_selftest, "run": cmd_run}[a.cmd](env, a)


if __name__ == "__main__":
    sys.exit(main())
