"""Shared locations for the analysis scripts.

REPO  repository root
DATA  released results (data/), read only
OUT   generated figures and tables (outputs/, not tracked by git)
RUNS  raw benchmark runs (<root>/runs with root = $WMBENCH_ROOT, else <repository>/work), as written by
      wmbench/run_local.py. Only needed by the Fig. 1 thumbnails; the other scripts fall back to the released copies.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
OUT = REPO / "outputs"
RUNS = Path(os.environ.get("WMBENCH_ROOT", REPO / "work")) / "runs"
