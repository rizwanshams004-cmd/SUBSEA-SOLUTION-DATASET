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
    "biofouling_mannix": {
        "title": "Automating the assessment of biofouling in images and video footage (Mannix et al.; Bloomfield et al., Sci. Rep. 2021)",
        "category": "biofouling severity + paint quality", "environment": "underwater-real (in-water hull surveys, ROV video)",
        "annotation": "image-level: fouling severity SLoF 0-2, paint quality 1-3, niche areas, original LoF 0-5; expert / MTurk agreement subsets",
        "licence": "CC-BY-4.0", "source": "https://doi.org/10.6084/m9.figshare.26537158", "status": "download",
        "figshare": 26537158, "skip": ["dinov2_vitB14.zip"],
    },
    "anode_inesctec": {
        "title": "ANODE: underwater dataset for sacrificial anode detection (Dionisio, Leite, Pinto; INESC TEC 2024)",
        "category": "anode (CP) detection", "environment": "underwater-real (sea: ATLANTIS test centre, DURIUS buoy) + pool",
        "annotation": "YOLO boxes", "licence": "CC-BY-SA-4.0", "source": "https://doi.org/10.25747/waw7-2f33",
        "status": "download",
        "files": {
            "fifish_durius_2023-09-27_1.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/261cf60f-0304-49e9-b635-e2f3fa75bb00/download/fifish_durius_2023-09-27_1.zip",
            "kame_durius_2023_10_13.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/69ad36e9-97ae-4963-9bea-a8860e8b30a4/download/kame_durius_2023_10_13.zip",
            "kame_durius_2023_07_06.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/75ad26bf-6bcb-4f8e-b55b-e30beba4f209/download/kame_durius_2023_07_06.zip",
            "kame_durius_2023_07_05.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/90fd2155-4b81-4900-b57a-5aaa5c4b7b3a/download/kame_durius_2023_07_05.zip",
            "sample.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/9e71658f-88a2-42f9-a569-6c40493b6c63/download/sample.zip",
            "kame_cras_pool_2023-11-08.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/c77f9d4a-d56a-4002-88d8-c583c6996398/download/kame_cras_pool_2023-11-08.zip",
            "kame_durius_2023_10_12.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/cbdf2e3b-bbdd-43f9-989b-63dee49a1ff0/download/kame_durius_2023_10_12.zip",
            "kame_cras_pool_2023-09-18.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/d551c5d8-54c9-4cfd-a915-8dd8b6d814b4/download/kame_cras_pool_2023-09-18.zip",
            "readme.txt": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/dfc51110-b1fe-4d15-bc55-7466e7005c01/download/readme",
            "fifish_durius_2023-09-27_3.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/ea070494-13fa-4e0c-89fb-03a1401d4659/download/fifish_durius_2023-09-27_3.zip",
            "fifish_durius_2023-09-27_2.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/edc57734-77b1-460f-843b-9045e4986bdc/download/fifish_durius_2023-09-27_2.zip",
            "kame_durius_2023_09_26.zip": "https://rdm.inesctec.pt/dataset/27fc7bb7-9fc8-44f4-9f10-77d3f15140c7/resource/f595bfe0-0ea0-4c38-9542-49d7fd754b5c/download/kame_durius_2023_09_26.zip"
        },
    },
    "dent_car_zenodo": {
        "title": "Minor Dent Detection Dataset for Car Body Panels (Baig 2025, arXiv 2508.15431)", "category": "deformation (dent)",
        "environment": "in-air (car body panels)", "annotation": "YOLO boxes, 1 class dent", "licence": "CC-BY-4.0",
        "source": "https://zenodo.org/records/16654735", "status": "download",
        "files": {"minor-dent-detection-dataset-v1.0.zip": "https://zenodo.org/api/records/16654735/files/danbaig/minor-dent-detection-dataset-v1.0.zip/content"},
    },
    "dent_dlr_plates": {
        "title": "Dataset for Aircraft Dent Detection utilizing Specular Reflection (vom Schemm, DLR 2025): metal PLATES part",
        "category": "deformation (dent)", "environment": "in-air (painted metal plates, specular reflection)",
        "annotation": "dents, labelled with an optical tracking system (format to be verified)", "licence": "MIT",
        "source": "https://zenodo.org/records/17900121", "status": "download",
        "files": {"plates-11.08-fulldata-split.zip": "https://zenodo.org/api/records/17900121/files/plates-11.08-fulldata-split.zip/content"},
    },
    "coating_twi_iso4628": {
        "title": "Designing and Evaluating Corrosion Sensing Coatings for Marine Environments (TWI, Melton 2021)",
        "category": "coating degradation (rust grade ISO 4628-3)", "environment": "in-air (coated panels: immersion, salt spray, offshore, coastal exposure)",
        "annotation": "photo sets; rust rated per BS EN ISO 4628-3:2016 (to be verified)", "licence": "CC-BY-4.0",
        "source": "https://doi.org/10.17632/v8dv2wm6td.1", "status": "download", "mendeley": "v8dv2wm6td",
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
        names = [f["filename"] for f in meta["files"]]
        (raw.parent / "mendeley_files.json").write_text(json.dumps(meta["files"], indent=1), encoding="utf-8")
        for f in meta["files"]:
            # several sets repeat a file name in different folders: never let one overwrite another
            fn = f["filename"] if names.count(f["filename"]) == 1 else f"{f['id'][:8]}_{f['filename']}"
            out = raw / fn
            if not out.exists():
                part = out.with_name(out.name + ".part")
                urllib.request.urlretrieve(f["content_details"]["download_url"], part)
                part.replace(out)
    elif "figshare" in spec:
        meta = json.load(urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{spec['figshare']}", timeout=60))
        for f in meta["files"]:
            out = raw / f["name"]
            if f["name"] in spec.get("skip", []):
                continue
            if not out.exists():
                print(f"  downloading {f['name']} ({f['size'] / 1e6:.0f} MB)", flush=True)
                part = out.with_name(out.name + ".part")
                urllib.request.urlretrieve(f["download_url"], part)
                part.replace(out)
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
