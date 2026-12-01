"""Build the upload bundle for the GCP run: <out>/code.tar, <out>/data.tar and <out>/manifest.json.

    python gcp/make_bundle.py --root <work dir> [--out <work dir>/gcp_bundle] [--code-only] [--exp1] [--sync]

code.tar  wmbench/ configs/ run_local.py gcp/ (pulled on every boot, so a new code.tar is a hotfix)
data.tar  runs/crop300/ for Tree-Ring, Gaussian Shading and Guidance-VS: meta, wm, neg (if present),
          results_crop, results_negpool, data/prompts.jsonl and the 200 donors (from colab_upload,
          the copy that went to Drive); videoseal/ code (no .git, assets, notebooks) and only the
          checkpoint Guidance-VS decodes with (ckpts/videoseal_y_256b_img.pth).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
METHODS = ("treering", "gaussian_shading", "guidance_vs")
VS_CKPT = "videoseal_y_256b_img.pth"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files() -> list[tuple[Path, str]]:
    out = [(REPO / "run_local.py", "run_local.py")]
    for d in ("wmbench", "configs", "gcp"):
        for p in sorted((REPO / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                out.append((p, p.relative_to(REPO).as_posix()))
    return out


def data_files(root: Path) -> tuple[list[tuple[Path, str]], dict]:
    run = root / "runs" / "crop300"
    out, counts = [], {}

    def add_dir(src: Path, arc: str, pattern: str = "*.png"):
        files = sorted(src.glob(pattern)) if src.exists() else []
        out.extend((p, f"{arc}/{p.name}") for p in files)
        counts[arc] = len(files)

    for m in METHODS:
        out.append((run / "meta" / f"{m}.jsonl", f"runs/crop300/meta/{m}.jsonl"))
        out.append((run / "results_crop" / f"{m}.csv", f"runs/crop300/results_crop/{m}.csv"))
        add_dir(run / "wm" / m, f"runs/crop300/wm/{m}")
        if m != "guidance_vs":
            add_dir(run / "neg" / m, f"runs/crop300/neg/{m}")
    for p in sorted((run / "results_negpool").glob("*.csv")):
        out.append((p, f"runs/crop300/results_negpool/{p.name}"))
    out.append((run / "data" / "prompts.jsonl", "runs/crop300/data/prompts.jsonl"))
    donors = run / "data" / "donors"
    if not donors.exists():
        donors = root / "colab_upload" / "wmbench_runs" / "crop300" / "data" / "donors"
    add_dir(donors, "runs/crop300/data/donors")
    vs = root / "videoseal"
    for p in sorted(vs.rglob("*")):
        rel = p.relative_to(vs)
        if p.is_file() and rel.parts[0] not in (".git", "ckpts", "assets", "notebooks", "docs") \
                and "__pycache__" not in rel.parts:
            out.append((p, f"videoseal/{rel.as_posix()}"))
    out.append((vs / "ckpts" / VS_CKPT, f"videoseal/ckpts/{VS_CKPT}"))
    return out, counts


def exp1_files(root: Path) -> tuple[list[tuple[Path, str]], dict]:
    """exp1 meta + watermarked images of the 8 post-hoc methods (no results: the direction-shift rows
    go to a new results_dirshift/), the TorchScript baselines and the PixelSeal checkpoint."""
    sys.path.insert(0, str(REPO))
    from run_local import EXP_D_METHODS

    run = root / "runs" / "exp1"
    out, counts = [], {}
    for m in EXP_D_METHODS:
        out.append((run / "meta" / f"{m}.jsonl", f"runs/exp1/meta/{m}.jsonl"))
        files = sorted((run / "wm" / m).glob("*.png"))
        out.extend((p, f"runs/exp1/wm/{m}/{p.name}") for p in files)
        counts[f"runs/exp1/wm/{m}"] = len(files)
    ts = sorted((root / "cache" / "wm_torchscript").glob("*.pt"))
    out.extend((p, f"cache/wm_torchscript/{p.name}") for p in ts)
    counts["cache/wm_torchscript"] = len(ts)
    out.append((root / "videoseal" / "ckpts" / "pixelseal_checkpoint.pth", "videoseal/ckpts/pixelseal_checkpoint.pth"))
    return out, counts


SYNC_COVERS = 150  # Exp D images per class (negatives = the first 150 exp1 covers)


def sync_files(root: Path) -> tuple[list[tuple[Path, str]], dict]:
    """SyncSeal study: the released TorchScript model and the exp1 covers it uses as negatives."""
    covers = sorted((root / "runs" / "exp1" / "data" / "covers").glob("*.png"))[:SYNC_COVERS]
    out = [(root / "cache" / "syncseal" / "syncmodel.jit.pt", "cache/syncseal/syncmodel.jit.pt")]
    out += [(p, f"runs/exp1/data/covers/{p.name}") for p in covers]
    return out, {"runs/exp1/data/covers": len(covers)}


def write_tar(path: Path, files: list[tuple[Path, str]]) -> int:
    missing = [str(p) for p, _ in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[:3]}")
    tmp = path.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as t:
        for p, arc in files:
            t.add(p, arcname=arc, recursive=False)
    tmp.replace(path)
    return path.stat().st_size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO.parent / "work"))
    ap.add_argument("--out", default=None, help="default <root>/gcp_bundle")
    ap.add_argument("--code-only", action="store_true", help="rebuild code.tar only (hotfix)")
    ap.add_argument("--exp1", action="store_true", help="also build data_exp1.tar (post-hoc direction shifts)")
    ap.add_argument("--sync", action="store_true", help="also build data_sync.tar (SyncSeal study)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "gcp_bundle"
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    code = code_files()
    man["code"] = {"files": len(code), "bytes": write_tar(out / "code.tar", code)}
    if not a.code_only:
        data, counts = data_files(root)
        man["data"] = {"files": len(data), "bytes": write_tar(out / "data.tar", data), "folders": counts,
                       "sha256": {arc: sha256(p) for p, arc in data if p.suffix in (".csv", ".jsonl", ".pth")}}
    if a.exp1:
        data, counts = exp1_files(root)
        man["data_exp1"] = {"files": len(data), "bytes": write_tar(out / "data_exp1.tar", data), "folders": counts,
                            "sha256": {arc: sha256(p) for p, arc in data if p.suffix in (".jsonl", ".pth", ".pt")}}
    if a.sync:
        data, counts = sync_files(root)
        man["data_sync"] = {"files": len(data), "bytes": write_tar(out / "data_sync.tar", data), "folders": counts,
                            "sha256": {arc: sha256(p) for p, arc in data if p.suffix == ".pt"}}
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    for k in ("code", "data", "data_exp1", "data_sync"):
        if k in man:
            print(f"{k}.tar: {man[k]['files']} files, {man[k]['bytes'] / 1e6:.1f} MB")
    for k in ("data", "data_exp1", "data_sync"):
        if k in man and not a.code_only:
            print(json.dumps(man[k]["folders"], indent=1))


if __name__ == "__main__":
    main()
