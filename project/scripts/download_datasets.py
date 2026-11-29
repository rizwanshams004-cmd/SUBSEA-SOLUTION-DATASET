"""Download public benchmark datasets named in the approach report into DATA_ROOT/data.

    python scripts/download_datasets.py uieb

UIEB (Li et al., TIP 2020): official Google Drive links from
https://li-chongyi.github.io/proj_benchmark.html
  raw-890.rar (665 MB), reference-890.rar (825 MB), challenging-60.rar (31 MB)
Licence: NON-COMMERCIAL academic use only; RE-DISTRIBUTION IS FORBIDDEN by the
authors, so UIEB must never be committed to git. The archives are encrypted; the
passwords are published on the project page (listed below). Extraction needs
UnRAR (WinRAR) or 7-Zip.

The SHA-256 of every archive is written to DATA_ROOT/data/<name>/SHA256SUMS on
first download, and checked on later runs.
LSUI and the corrosion/rust sets are already versioned in ../datasets/.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA  # noqa: E402

GDRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
DATASETS = {
    "uieb": {
        "raw-890.rar": GDRIVE.format("12W_kkblc2Vryb9zHQ6BfGQ_NKUfXYk13"),
        "reference-890.rar": GDRIVE.format("1cA-8CzajnVEL4feBRKdBxjEe6hwql6Z7"),
        "challenging-60.rar": GDRIVE.format("1Ew_r83nXzVk0hlkfuomWqsAIxuq6kaN4"),
    },
    # LIACi (Waszak et al., IEEE JOE 2023): underwater ship-inspection images with pixel
    # masks for corrosion, paint peel, marine growth, defects and ship parts.
    # Licence CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike). 1.04 GB.
    "liaci": {
        "data.zip": "https://liaci.sintef.cloud/download_data/data.zip",
    },
    # UVE-38K Part I (Qi et al., github.com/TrentQiQ/UVE-38K): 5 REAL underwater videos
    # (frames) with inter-frame-consistent references. 2.7 GB. Academic use; cite the
    # authors. NOTE: UnDIVE was fine-tuned on UVE-38K, so its scores here are not leakage-free.
    "uve38k_part1": {
        **{f"raw_{v}.zip": GDRIVE.format(i) for v, i in (
            ("coral", "1cQaHCu_Wr7NqA9lCvFiPx-O4HPPMZAtd"), ("cuttlefish", "19phF7buRBK6aZzeCdixYLvs1n6UO3Bs3"),
            ("dive", "1d1lsM9ZfMyfDS0up9HaSyB9tsYZT2ENO"), ("marine_ranching_4", "1PyfVSy3PiCZrbnsGqiZTcJGjL8EOt-FM"),
            ("shark", "1rN6bzOD6kLt6VFTuqeLHnsuT2qzf9Ypo"))},
        **{f"ref_{v}.zip": GDRIVE.format(i) for v, i in (
            ("coral", "12r-SSZksxZuPSXbppL3w7ibm3zr9cr9J"), ("cuttlefish", "1IVVOofgySz8bGERzzL_dDmfgL0kKu14Z"),
            ("dive", "1zWHSrf_NBfxrGarqS1XfRWEajTsxDtHo"), ("marine_ranching_4", "1UVZazgF2xaxfn5sWN7hRvYpJc768m5Xh"),
            ("shark", "1W77o1MhlZy17-7q_Hcyu1WajDFrB-5xE"))},
    },
}
MAGIC = {".rar": b"Rar!", ".zip": b"PK\x03\x04"}
# published on https://li-chongyi.github.io/proj_benchmark.html
PASSWORDS = {"raw-890.rar": "1234567", "reference-890.rar": "8901234", "challenging-60.rar": "5678901"}
UNRAR_PATHS = [Path(r"C:\Program Files\WinRAR\UnRAR.exe"), Path(r"C:\Program Files (x86)\WinRAR\UnRAR.exe")]
SEVENZIP_PATHS = [Path(r"C:\Program Files\7-Zip\7z.exe")]


def _find(name: str, candidates: list[Path]) -> str | None:
    return shutil.which(name) or next((str(p) for p in candidates if p.is_file()), None)


def extract(archive: Path, out_dir: Path, password: str | None) -> None:
    pw = password or "-"
    unrar, sevenz = _find("unrar", UNRAR_PATHS), _find("7z", SEVENZIP_PATHS)
    if unrar:
        cmd = [unrar, "x", "-o+", "-inul", f"-p{pw}", str(archive), str(out_dir) + "/"]
    elif sevenz:
        cmd = [sevenz, "x", "-y", f"-p{pw}", f"-o{out_dir}", str(archive)]
    else:
        raise SystemExit("Install WinRAR (UnRAR) or 7-Zip to extract the encrypted archives.")
    subprocess.run(cmd, check=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


IMAGE_MAGIC = {".png": b"\x89PNG", ".jpg": b"\xff\xd8", ".jpeg": b"\xff\xd8", ".bmp": b"BM"}


def _extraction_ok(out_dir: Path, sample: int = 20) -> bool:
    """True if the extracted images really are images (checks the first bytes of a sample)."""
    files = sorted(p for p in out_dir.rglob("*") if p.suffix.lower() in IMAGE_MAGIC)[:sample]
    for p in files:
        with open(p, "rb") as fh:
            if not fh.read(8).startswith(IMAGE_MAGIC[p.suffix.lower()]):
                return False
    return True


def download(name: str) -> None:
    root = DATA / name
    root.mkdir(parents=True, exist_ok=True)
    sums_file = root / "SHA256SUMS"
    known = dict(line.split()[::-1] for line in sums_file.read_text().splitlines()) if sums_file.exists() else {}
    for fname, url in DATASETS[name].items():
        path = root / fname
        if not path.exists():
            print(f"downloading {fname} ...", flush=True)
            urllib.request.urlretrieve(url, path)
        with open(path, "rb") as fh:
            head = fh.read(4000)
        if not head.startswith(MAGIC[path.suffix.lower()]):  # e.g. Google Drive error page
            text = head.decode(errors="ignore")
            path.unlink()
            reason = "Google Drive download quota exceeded (resets within ~24 h)" \
                if "Quota exceeded" in text else "server returned a web page, not the archive"
            print(f"SKIPPED {fname}: {reason}. Re-run this script later.")
            continue
        digest = sha256(path)
        if fname in known and known[fname] != digest:
            raise SystemExit(f"hash mismatch: {fname}")
        known[fname] = digest
        out_dir = root / Path(fname).stem
        if out_dir.exists() and not _extraction_ok(out_dir):
            # e.g. an earlier attempt with Windows 'tar' wrote ENCRYPTED bytes into .png files
            print(f"{fname}: extracted files are not valid images, extracting again")
            shutil.rmtree(out_dir)
        if not out_dir.exists() or not any(out_dir.rglob("*.*")):
            out_dir.mkdir(exist_ok=True)
            if path.suffix.lower() == ".zip":
                import zipfile
                with zipfile.ZipFile(path) as z:
                    z.extractall(out_dir)
            else:
                extract(path, out_dir, PASSWORDS.get(fname))
        n = sum(1 for p in out_dir.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        print(f"{fname}: {digest[:16]}...  {n} images in {out_dir}")
    sums_file.write_text("".join(f"{h}  {f}\n" for f, h in sorted(known.items())))


if __name__ == "__main__":
    for n in sys.argv[1:] or DATASETS:
        download(n)
