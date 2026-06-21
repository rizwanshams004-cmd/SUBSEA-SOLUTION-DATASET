"""Shared utilities: logging, retry, checksums, dedup index, archive extraction."""
from __future__ import annotations

import csv
import functools
import hashlib
import logging
import os
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = REPO_ROOT / "metadata"
LOG_CSV = METADATA_DIR / "download_log.csv"
LOG_FIELDS = ["timestamp", "dataset_id", "source_type", "url", "status", "detail"]

METADATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(METADATA_DIR / "download.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("industrial-vision-datasets")


def retry(times: int = 3, backoff: float = 2.0, exceptions: tuple = (Exception,)):
    """Retry decorator with exponential backoff."""

    def decorator(fn: Callable):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: BLE001
                    last_exc = exc
                    wait = backoff ** attempt
                    log.warning(
                        "Attempt %d/%d failed for %s: %s (retrying in %.1fs)",
                        attempt, times, fn.__name__, exc, wait,
                    )
                    if attempt < times:
                        time.sleep(wait)
            raise last_exc

        return wrapper

    return decorator


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def log_event(dataset_id: str, source_type: str, url: str, status: str, detail: str = ""):
    is_new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_id": dataset_id,
            "source_type": source_type,
            "url": url,
            "status": status,
            "detail": detail,
        })


class DedupIndex:
    """Tracks sha256 checksums of already-downloaded files to skip duplicates."""

    def __init__(self, path: Path = METADATA_DIR / "checksum_index.csv"):
        self.path = path
        self.seen: dict[str, str] = {}
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.seen[row["sha256"]] = row["path"]

    def is_duplicate(self, file_path: Path) -> bool:
        checksum = sha256_file(file_path)
        if checksum in self.seen and Path(self.seen[checksum]).resolve() != file_path.resolve():
            return True
        self.seen[checksum] = str(file_path)
        return False

    def save(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sha256", "path"])
            for checksum, path in self.seen.items():
                writer.writerow([checksum, path])


def extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract zip/tar/7z archives. Returns True on success."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    try:
        if suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(dest_dir)
        elif suffix in (".tar", ".gz", ".tgz", ".bz2") or archive_path.name.endswith(".tar.gz"):
            with tarfile.open(archive_path) as tf:
                tf.extractall(dest_dir)
        elif suffix == ".7z":
            import py7zr

            with py7zr.SevenZipFile(archive_path, mode="r") as zf:
                zf.extractall(dest_dir)
        elif suffix == ".rar":
            import patoolib

            patoolib.extract_archive(str(archive_path), outdir=str(dest_dir))
        else:
            return False
        log.info("Extracted %s -> %s", archive_path.name, dest_dir)
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("Extraction failed for %s: %s", archive_path, exc)
        return False


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def iter_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file():
            yield path
