"""Restart the spot VM after a preemption, until it stops on its own (STOP in gs://<bucket>/out/state/).

    python gcp/watchdog.py --project PROJECT --vm wm-l4 --zone us-central1-a --bucket <bucket> [--every 600]

One line per check (VM status, STOP reason, progress). Exits once the VM has stopped itself
(done / budget / wait_neg / failed ...) and prints its last progress.json.
Second guard on spending: the VM's meter syncs out/state/usage_seconds every 10 minutes; if the VM
has been running for 45 min and that object is older than 45 min, the meter (and with it the budget
cap) is dead, so the watchdog stops the VM and exits.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

STALE_MIN = 45

# the SDK installer's PATH entry is missing in processes started before the install
GCLOUD = shutil.which("gcloud") or os.path.expandvars(
    r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd")


def gc(*args, timeout: int = 180) -> tuple[int, str]:
    """Run gcloud. Arguments must not contain spaces or parentheses: on Windows gcloud.cmd goes
    through cmd.exe, which breaks on them (so --format=json, never --format=value(...))."""
    try:
        r = subprocess.run([GCLOUD, *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout if r.returncode == 0 else r.stderr).strip()
    except Exception as e:
        return 1, str(e)


def gc_json(*args) -> dict | None:
    rc, out = gc(*args, "--format=json")
    try:
        return json.loads(out) if rc == 0 else None
    except ValueError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--vm", required=True)
    ap.add_argument("--zone", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--every", type=int, default=600, help="seconds between checks")
    ap.add_argument("--once", action="store_true", help="one check, then exit (test)")
    a = ap.parse_args(argv)
    while True:
        vm = gc_json("compute", "instances", "describe", a.vm, "--zone", a.zone, "--project", a.project)
        rc, status = (0, vm["status"]) if vm else (1, "")
        rc_s, stop = gc("storage", "cat", f"gs://{a.bucket}/out/state/STOP")
        stop = stop if rc_s == 0 else ""
        rc_p, prog = gc("storage", "cat", f"gs://{a.bucket}/out/state/progress.json")
        p = {}
        if rc_p == 0:
            try:
                p = json.loads(prog)
            except ValueError:
                pass
        print(f"{datetime.now():%m-%d %H:%M} {status if rc == 0 else 'describe failed'} STOP={stop or '-'} "
              f"phase={p.get('phase')} left={p.get('inversion_left')} rate={p.get('det_per_hour')}/h "
              f"spent=${p.get('spent_usd')} projected=${p.get('est_total_usd')}", flush=True)
        if rc == 0 and status == "RUNNING":
            obj = gc_json("storage", "objects", "describe", f"gs://{a.bucket}/out/state/usage_seconds")
            try:
                t_now = datetime.now(timezone.utc)
                up_min = (t_now - datetime.fromisoformat(vm["lastStartTimestamp"])).total_seconds() / 60
                age_min = (t_now - datetime.fromisoformat(obj["update_time"])).total_seconds() / 60 if obj else float("inf")
            except (KeyError, TypeError, ValueError):
                up_min = age_min = 0
            if up_min > STALE_MIN and age_min > STALE_MIN:
                print(f"  meter silent for {age_min:.0f} min while running {up_min:.0f} min: stopping the VM", flush=True)
                gc("compute", "instances", "stop", a.vm, "--zone", a.zone, "--project", a.project, "--async")
                return 2
        if rc == 0 and status in ("TERMINATED", "STOPPED"):
            if stop:
                print(f"VM stopped itself: {stop}\n{json.dumps(p, indent=1)}", flush=True)
                return 0
            rc_st, out = gc("compute", "instances", "start", a.vm, "--zone", a.zone, "--project", a.project, "--async")
            print("  restart requested" if rc_st == 0 else f"  restart failed: {out[-300:]}", flush=True)
        if a.once:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
