"""Download external defect datasets found in the dataset survey (docs/DATASET_SURVEY.md).

    python scripts/download_external.py              # every dataset with status "download"
    python scripts/download_external.py uwcrack_zenodo

Only datasets whose licence permits research use are listed with status "download". Each goes to
DATA_ROOT/data/external/<id>/raw/ with a provenance.json (source, licence, environment, SHA-256 of every
downloaded file). Nothing here is committed to git.

environment: "underwater-real" | "underwater-tank" (real camera, controlled tank) | "in-air" | "synthetic"
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
import zipfile

# some hosts (Mendeley S3 links, Zenodo) refuse the default Python-urllib agent
_op = urllib.request.build_opener()
_op.addheaders = [("User-Agent", "dataset-survey/1.0")]
urllib.request.install_opener(_op)
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA  # noqa: E402

EXT = DATA / "external"
ZEN = "https://zenodo.org/records/{rid}/files/{name}?download=1"

REGISTRY = {
    "uwcrack_zenodo": {
        "title": "Underwater Structural Surface Crack Segmentation Dataset", "category": "crack",
        "environment": "underwater-real (to be verified by inspection)", "annotation": "segmentation (to be verified)",
        "licence": "CC-BY-4.0", "source": "https://zenodo.org/records/24555176", "status": "download",
        "files": {"wenxide_underwater crack dataset.zip": ZEN.format(rid=24555176, name="wenxide_underwater%20crack%20dataset.zip")},
    },
    "uwcrack_kaggle_ren": {
        "title": "Underwater_crack (S. Teng, Mendeley 10.17632/g962rbm77b.1, CC BY 4.0; same file re-uploaded on Kaggle by renshuddd as CC0)",
        "category": "crack", "environment": "underwater-real (to be verified)",
        "annotation": "to be verified", "licence": "CC-BY-4.0 (original Mendeley record; attribute S. Teng)",
        "source": "https://data.mendeley.com/datasets/g962rbm77b/1",
        "status": "download", "kaggle": "renshuddd/underwater-crack",
    },
    "uwobjcrack_kaggle_sam": {
        "title": "Object and Crack detection underwater dataset (Kaggle samarth27112004)", "category": "crack",
        "environment": "underwater (to be verified)", "annotation": "COCO json (to be verified)", "licence": "Apache-2.0",
        "source": "https://www.kaggle.com/datasets/samarth27112004/object-and-crack-detection-underwater-dataset",
        "status": "download", "kaggle": "samarth27112004/object-and-crack-detection-underwater-dataset",
    },
    "uwleak_zenodo": {
        "title": "Underwater Pipeline Leak Dataset: Experimental Images from Tank Simulations of Fluid and Gas Releases",
        "category": "leak", "environment": "underwater-tank", "annotation": "image-level leak / no-leak (to be verified)",
        "licence": "CC-BY-4.0", "source": "https://zenodo.org/records/16899246", "status": "download",
        "files": {"leak.zip": ZEN.format(rid=16899246, name="leak.zip"), "noleak.zip": ZEN.format(rid=16899246, name="noleak.zip")},
    },
    "corrosion_vt_cs": {
        "title": "Corrosion Condition State Semantic Segmentation Dataset (Bianchi & Hebdon, Virginia Tech)",
        "category": "corrosion+severity", "environment": "in-air (bridge steel)",
        "annotation": "semantic masks, condition states good/fair/poor/severe (AASHTO / BIRM guidelines)",
        "licence": "CC0", "source": "https://doi.org/10.7294/16624663", "status": "download",
        "figshare": 16624663,
    },
    "corrosion_ostrava": {
        "title": "Corrosion in Industrial Complexes in Ostrava", "category": "corrosion", "environment": "in-air (industrial)",
        "annotation": "segmentation masks", "licence": "CC-BY-4.0", "source": "https://zenodo.org/records/11235637",
        "status": "download",
        "files": {"corrosion-in-industrial-complexes-in-ostrava.zip": ZEN.format(rid=11235637, name="corrosion-in-industrial-complexes-in-ostrava.zip")},
    },
    "yolo26_liaci_code": {
        "title": "Code, splits and frame-group assignment of 'Underwater Corrosion Detection with YOLO26' (LIACi)",
        "category": "method/splits", "environment": "n/a", "annotation": "n/a", "licence": "MIT",
        "source": "https://doi.org/10.5281/zenodo.23337632", "status": "download",
        "files": {"paper_code_release-v3.0.zip": "https://zenodo.org/api/records/23867368/files/LuisBulJim/paper_code_release-v3.0.zip/content"},
    },
    "hull_corrosion_mavecodd": {
        "title": "MaVeCoDD: Marine Vessel Hull Corrosion in Dry-Dock Images", "category": "corrosion (ship hull)",
        "environment": "in-air (hull in dry dock)", "annotation": "pixel label images (*_label.jpg)",
        "licence": "CC-BY-4.0", "source": "https://data.mendeley.com/datasets/ry392rp8cj/1", "status": "download",
        "mendeley": "ry392rp8cj",
    },
    "hull_kaggle_dhinesh": {
        "title": "Hull Inspection for ship (Kaggle dhineshbabbu)", "category": "crack (hull)", "environment": "to be verified",
        "annotation": "YOLO txt (to be verified)", "licence": "MIT",
        "source": "https://www.kaggle.com/datasets/dhineshbabbu/hull-inspection-for-ship", "status": "download",
        "kaggle": "dhineshbabbu/hull-inspection-for-ship",
    },
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(dsid: str) -> None:
    spec = REGISTRY[dsid]
    raw = EXT / dsid / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if "kaggle" in spec:
        if not any(raw.iterdir()):
            kaggle = str(Path(sys.executable).parent / "kaggle.exe")
            subprocess.run([kaggle, "datasets", "download", "-d", spec["kaggle"], "-p", str(raw), "--unzip"], check=True)
    elif "mendeley" in spec:
        meta = json.load(urllib.request.urlopen(urllib.request.Request(
            f"https://data.mendeley.com/public-api/datasets/{spec['mendeley']}", headers={"User-Agent": "dataset-survey"}), timeout=60))
        for f in meta["files"]:
            out = raw / f["filename"]
            if not out.exists():
                urllib.request.urlretrieve(f["content_details"]["download_url"], out)
    elif "figshare" in spec:
        meta = json.load(urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{spec['figshare']}", timeout=60))
        for f in meta["files"]:
            out = raw / f["name"]
            if not out.exists():
                print(f"  downloading {f['name']} ({f['size'] / 1e6:.0f} MB)", flush=True)
                urllib.request.urlretrieve(f["download_url"], out)
    else:
        for name, url in spec["files"].items():
            out = raw / name
            if not out.exists():
                print(f"  downloading {name}", flush=True)
                part = out.with_name(out.name + ".part")   # rename when complete: a cut download is never mistaken for a finished one
                urllib.request.urlretrieve(url, part)
                part.replace(out)
    # unpack every zip next to itself (once)
    for z in raw.rglob("*.zip"):
        dest = z.with_suffix("")
        if not dest.exists():
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
    files = {str(p.relative_to(raw)): sha256(p) for p in sorted(raw.rglob("*")) if p.is_file() and p.suffix.lower() in (".zip", ".rar", ".pdf", ".rtf", ".json")}
    (EXT / dsid / "provenance.json").write_text(json.dumps({**{k: v for k, v in spec.items() if k != "files"},
                                                           "id": dsid, "sha256": files}, indent=2), encoding="utf-8")
    n = sum(1 for p in raw.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
    print(f"{dsid}: {n} image files in {raw}")


if __name__ == "__main__":
    for d in sys.argv[1:] or [k for k, v in REGISTRY.items() if v["status"] == "download"]:
        try:
            fetch(d)
        except Exception as exc:
            print(f"{d}: FAILED ({exc})")
