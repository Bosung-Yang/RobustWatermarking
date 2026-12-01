"""Back up the VM's output from the bucket and (with --merge) put it into the local results.

    python gcp/fetch_results.py --bucket <bucket> [--merge]
    python gcp/fetch_results.py --from-dir <already downloaded out/> --root <test root> --merge

1. gs://<bucket>/out/ -> <root>/gcp_out/<UTC time>/ (results_crop, results_negpool, exp1/..., state with logs)
2. per CSV: rows, duplicate ((policy,) image, is_wm, attack) keys, error rows, and whether every row of the local
   CSV is also in the downloaded one (the VM started from the local file, so it must be a superset)
3. --merge: each local CSV that passes 2 is copied to results_*/pre_gcp_<time>/ and replaced
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

GCLOUD = shutil.which("gcloud") or os.path.expandvars(
    r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd")
# folder inside out/  ->  local folder under <root>
DIRS = {"results_crop": "runs/crop300/results_crop", "results_negpool": "runs/crop300/results_negpool",
        "exp1/results_dirshift": "runs/exp1/results_dirshift",
        "exp1/results_preprocess_sync": "runs/exp1/results_preprocess_sync"}
KEY_COLS = ("policy", "image_id", "is_wm", "attack")  # whichever of these a CSV has identify its rows


def keys_of(path: Path) -> tuple[list, int]:
    """(list of row keys, error rows); the key is (policy,) image_id, is_wm, attack as far as present."""
    if not path.exists():
        return [], 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c for c in KEY_COLS if c in (reader.fieldnames or [])]
        rows = list(reader)
    return [tuple(r[c] for c in cols) for r in rows], sum(bool(r.get("error")) for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket")
    ap.add_argument("--root", default=os.environ.get("WMBENCH_ROOT", str(Path(__file__).resolve().parents[2] / "work")))
    ap.add_argument("--from-dir", help="skip the download, check/merge this folder")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if a.from_dir:
        src = Path(a.from_dir)
    else:
        src = Path(a.root) / "gcp_out" / stamp
        src.mkdir(parents=True)
        r = subprocess.run([GCLOUD, "storage", "rsync", "--recursive", f"gs://{a.bucket}/out", str(src)])
        if r.returncode:
            print("download failed")
            return 1
    print(f"backup: {src}")
    ok_all, merged = True, []
    for d, local in DIRS.items():
        for p in sorted((src / d).glob("*.csv")):
            new, err = keys_of(p)
            dst = Path(a.root) / local / p.name
            old, _ = keys_of(dst)
            new_set = set(new)
            dupes = len(new) - len(new_set)
            lost = len(set(old) - new_set)
            ok = dupes == 0 and lost == 0 and len(new) >= len(old)
            ok_all &= ok
            print(f"  {d}/{p.name}: {len(new)} rows (local {len(old)}, +{len(new_set) - len(set(old) & new_set)} new), "
                  f"duplicates {dupes}, errors {err}, local rows missing {lost} -> {'ok' if ok else 'NOT OK'}")
            if a.merge and ok:
                if dst.exists():
                    bak = dst.parent / f"pre_gcp_{stamp}"
                    bak.mkdir(exist_ok=True)
                    shutil.copy2(dst, bak / p.name)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                merged.append(f"{d}/{p.name}")
    for f in ("STOP", "progress.json"):
        q = src / "state" / f
        if q.exists():
            print(f"state/{f}: {q.read_text(encoding='utf-8')[:600]}")
    if a.merge:
        print(f"merged: {merged}")
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())
