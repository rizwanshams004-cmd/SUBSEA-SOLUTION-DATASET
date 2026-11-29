"""Read-only loaders for everything the dashboard shows. No numbers are invented here:
each function reads a file produced by the pipeline, or returns None if it does not exist yet."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from ..paths import DATA, PROJECT_ROOT, REPO_DATASETS, RUNS, THIRD_PARTY, WORKSPACE


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_csv(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


# ---------------- Stages A-C -------------------------------------------------------
def inspections() -> list[Path]:
    """Inspection folders that completed Stage A."""
    if not WORKSPACE.is_dir():
        return []
    return sorted(p for p in WORKSPACE.iterdir() if (p / "manifests" / "processing.json").is_file())


def manifest(root: Path) -> dict | None:
    return read_json(root / "manifests" / "processing.json")


def source(root: Path) -> dict | None:
    return read_json(root / "metadata" / "source.json")


def timing(root: Path) -> dict | None:
    return read_json(root / "metadata" / "timing.json")


def frame_quality(root: Path) -> pd.DataFrame | None:
    return read_csv(root / "metrics" / "frame_quality.csv")


def clips(root: Path) -> dict | None:
    return read_json(root / "clips" / "clips.json")


def clip_branches(root: Path, clip_id: str) -> dict[str, dict]:
    out = {}
    for p in sorted((root / "clips" / clip_id).glob("*/branch.json")):
        out[p.parent.name] = read_json(p)
    return out


def selection(root: Path, clip_id: str) -> dict | None:
    return read_json(root / "clips" / clip_id / "selection.json")


# ---------------- Stage E -----------------------------------------------------------
def stage_e_runs() -> list[Path]:
    base = WORKSPACE / "stage_e"
    return sorted(p for p in base.iterdir() if (p / "summary.md").is_file()) if base.is_dir() else []


# ---------------- detector -------------------------------------------------------------
def detector_runs() -> list[Path]:
    base = RUNS / "detector"
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_") and (p / "args.yaml").is_file())


def study_runs() -> list[Path]:
    """Leakage-safe G-series (runs/phase0/G*) and external-data runs (runs/ext/**), newest study first."""
    out = []
    for base in (RUNS / "phase0", RUNS / "ext"):
        if base.is_dir():
            out += sorted(p.parent for p in base.rglob("args.yaml") if not any(x.startswith("_") for x in p.parts))
    return out


def run_args(run: Path) -> dict:
    """Ultralytics args.yaml (flat key: value lines; enough for epochs/batch/model/data)."""
    out = {}
    try:
        for line in (run / "args.yaml").read_text(encoding="utf-8").splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def run_results(run: Path) -> pd.DataFrame | None:
    df = read_csv(run / "results.csv")
    if df is not None:
        df.columns = [c.strip() for c in df.columns]
    return df


EXPECTED_RUNS = [
    ("R1_original", "original", "baseline"),
    ("R2_enhanced (conservative)", "conservative", "always enhance"),
    ("R3_mixed (conservative)", "original + conservative", "enhancement as augmentation"),
    ("R4_control", "original x2", "control for R3"),
    ("R2_enhanced (uvenet)", "uvenet", "always enhance with UVE-Net"),
    ("R2_enhanced (selective)", "selective", "approach's selective rule"),
    ("R3_mixed (selective)", "original + selective", "selective as augmentation"),
]


def run_label(run: Path) -> str:
    n = run.name
    regime = n.split("_")[0]
    if regime in ("R1", "R4"):
        return {"R1": "R1_original", "R4": "R4_control"}[regime]
    enh = n.split("_")[2] if regime in ("R2", "R3") else ""
    return f"{'R2_enhanced' if regime == 'R2' else 'R3_mixed'} ({enh})"


def cross_eval() -> dict | None:
    return read_json(RUNS / "detector" / "cross_eval.json")


# ---------------- datasets ----------------------------------------------------------------
LIACI = DATA / "liaci" / "data" / "LIACi_dataset_pretty"
YOLO_DS = WORKSPACE / "detection" / "datasets"


def repo_datasets() -> pd.DataFrame | None:
    return read_csv(REPO_DATASETS / "metadata" / "datasets.csv")


def downloaded_datasets() -> list[dict]:
    rows = []

    def count(p: Path) -> int:
        return sum(1 for x in p.rglob("*") if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")) if p.is_dir() else 0

    rows.append({"dataset": "LIACi", "type": "underwater ship inspection, pixel masks (10 classes)",
                 "images": count(LIACI / "images"), "licence": "CC BY-NC-SA 4.0", "used for": "Phase 7 detector"})
    rows.append({"dataset": "UIEB raw-890 / challenging-60", "type": "underwater images (references pending: Drive quota)",
                 "images": count(DATA / "uieb" / "raw-890") + count(DATA / "uieb" / "challenging-60"),
                 "licence": "non-commercial, no redistribution", "used for": "Stage E (when references arrive)"})
    rows.append({"dataset": "UVE-38K Part I", "type": "5 real underwater videos + references (frames)",
                 "images": count(DATA / "uve38k_part1"), "licence": "academic; UnDIVE trained on it",
                 "used for": "Stage E temporal study"})
    lsui = REPO_DATASETS / "underwater_enhancement" / "lsui_dataset" / "LSUI"
    rows.append({"dataset": "LSUI (in repo)", "type": "paired underwater images", "images": count(lsui),
                 "licence": "academic", "used for": "Stage E paired benchmark"})
    return rows


def liaci_class_counts() -> pd.DataFrame | None:
    coco = read_json(LIACI / "coco-labels.json")
    if not coco:
        return None
    names = {c["id"]: c["name"] for c in coco["categories"]}
    counts: dict[str, int] = {}
    imgs: dict[str, set] = {}
    for a in coco["annotations"]:
        n = names[a["category_id"]]
        counts[n] = counts.get(n, 0) + 1
        imgs.setdefault(n, set()).add(a["image_id"])
    return pd.DataFrame([{"class": k, "instances": v, "images": len(imgs[k])} for k, v in counts.items()]
                        ).sort_values("instances", ascending=False)


def liaci_split_counts() -> dict | None:
    p = LIACI / "train_test_split.csv"
    if not p.is_file():
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    out: dict[str, int] = {}
    for r in rows:
        out[r["split"]] = out.get(r["split"], 0) + 1
    return out


def selective_decisions_liaci() -> pd.DataFrame | None:
    return read_csv(YOLO_DS / "liaci_selective" / "selective_decisions.csv")


# ---------------- findings (risk register) ---------------------------------------------
def findings_sets() -> list[tuple[str, str]]:
    """(run name, variant) pairs for which `uwinspect detector findings` has been run."""
    out = []
    for p in sorted((RUNS / "detector").glob("*/findings/*_images.csv")) if (RUNS / "detector").is_dir() else []:
        out.append((p.parent.parent.name, p.name.removesuffix("_images.csv")))
    return out


def findings(run: str, variant: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    d = RUNS / "detector" / run / "findings"
    return (read_csv(d / f"{variant}_instances.csv"), read_csv(d / f"{variant}_images.csv"),
            read_json(d / f"{variant}_summary.json"))


# ---------------- tasks (status is derived from files that exist) -------------------------
def tasks() -> list[dict]:
    insp = inspections()
    runs = {run_label(r): r for r in detector_runs()}

    def run_state(label: str) -> str:
        r = runs.get(label)
        if r is None:
            return "pending"
        if (r / "eval.json").is_file():
            return "done"
        return "running" if (r / "results.csv").is_file() or (r / "weights").is_dir() else "starting"

    lsui = WORKSPACE / "stage_e" / "lsui_test400"
    t = [
        ("Stage A: evidence ingestion + integrity checks", "done" if insp else "pending"),
        ("Stage B: quality analysis, clips, keyframes", "done" if any((p / "clips/clips.json").is_file() for p in insp) else "pending"),
        ("Stage C: 6 enhancement branches + safety checks + selection",
         "done" if any((p / "selected/selection.json").is_file() for p in insp) else "pending"),
        ("Official models installed (UVE-Net, UnDIVE, SlowTV)",
         "done" if all((THIRD_PARTY / w).is_file() for w in ("uvenet/repo/UVE-Net/pretrained/large_net_g.pth",
                                                             "undive/weights/UnDIVE_100.pth", "slowtv/weights/kbr.ckpt"))
         else "pending"),
        ("Stage E: LSUI 400 pairs, all branches", "done" if (lsui / "summary.md").is_file() else "pending"),
        ("Stage E: LSUI with the selective rule",
         "done" if (lsui / "selective_decisions.csv").is_file() else "pending"),
        ("Stage E: UIEB paired benchmark", "done" if (WORKSPACE / "stage_e" / "uieb_test400" / "summary.md").is_file()
         else "blocked (UIEB reference archive: Google Drive quota)"),
        ("Stage E: temporal study on real video (UVE-38K)",
         "done" if (WORKSPACE / "stage_e" / "temporal_uve38k" / "summary.md").is_file() else
         ("running" if any(p.name.startswith("uve38k_") for p in insp) else "pending")),
        ("LIACi datasets: original / conservative / selective / uvenet",
         " / ".join("yes" if (YOLO_DS / f"liaci_{v}" / "data.yaml").is_file() else "no"
                    for v in ("original", "conservative", "selective", "uvenet"))),
    ]
    t += [(f"Detector {label}", run_state(label)) for label, _, _ in EXPECTED_RUNS]
    t += [
        ("Detector cross-evaluation + prediction images", "done" if cross_eval() else "pending"),
        ("Experimental report (docs/EXPERIMENTAL_REPORT.md)",
         "done" if (PROJECT_ROOT / "docs" / "EXPERIMENTAL_REPORT.md").is_file() else "pending"),
        ("Stage D: manual ROI annotation tool", "pending (next)"),
        ("Stage F: local application (this dashboard = first version)", "in progress"),
    ]
    return [{"task": a, "status": b} for a, b in t]
