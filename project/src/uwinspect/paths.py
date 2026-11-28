"""Where large, non-versioned files live.

Code is in git; model weights, third-party repositories, caches, downloaded
datasets and pipeline outputs are NOT (they are gigabytes). They live under one
DATA ROOT, chosen in this order:

1. environment variable  UWINSPECT_DATA
2. project/local_paths.toml   ->   [paths] data_root = "D:/FYP"   (git-ignored)
3. default: project/.data

DATA_ROOT/
  third_party/   official model code + weights   (scripts/setup_third_party.py)
  data/          extra datasets, e.g. UIEB       (scripts/download_datasets.py)
  workspace/     inspection outputs (Stages A-E)
  runs/          training runs (detector)
  .cache/        pip / torch / huggingface / matplotlib caches, temp files
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]      # .../project
REPO_ROOT = PROJECT_ROOT.parent                         # .../SUBSEA-SOLUTION-DATASET
REPO_DATASETS = REPO_ROOT / "datasets"                  # datasets versioned in this repo


def _data_root() -> Path:
    env = os.environ.get("UWINSPECT_DATA")
    if env:
        return Path(env)
    local = PROJECT_ROOT / "local_paths.toml"
    if local.is_file():
        with open(local, "rb") as fh:
            root = tomllib.load(fh).get("paths", {}).get("data_root")
        if root:
            return Path(root)
    return PROJECT_ROOT / ".data"


DATA_ROOT = _data_root()
THIRD_PARTY = DATA_ROOT / "third_party"
DATA = DATA_ROOT / "data"
WORKSPACE = DATA_ROOT / "workspace"
RUNS = DATA_ROOT / "runs"
CACHE = DATA_ROOT / ".cache"


def use_data_drive_for_caches() -> None:
    """Point every library cache and temp dir at DATA_ROOT/.cache (keeps C: free)."""
    for var, sub in (("MPLCONFIGDIR", "mpl"), ("HF_HOME", "hf"), ("TORCH_HOME", "torch"),
                     ("YOLO_CONFIG_DIR", "ultralytics"), ("TMP", "tmp"), ("TEMP", "tmp")):
        p = CACHE / sub
        p.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(var, str(p))
