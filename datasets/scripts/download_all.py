#!/usr/bin/env python3
"""Download every dataset listed in sources.py into the datasets/ tree.

Handles four source types:
    kaggle      -> Kaggle API (requires ~/.kaggle/kaggle.json)
    huggingface -> huggingface_hub.snapshot_download (public repos, no token needed)
    roboflow    -> metadata-only collection (see roboflow_datasets.csv) unless
                   ROBOFLOW_API_KEY is set, in which case specific dataset
                   slugs passed via --roboflow-dataset are downloaded too
    website     -> scrape page for direct archive links (zip/tar/7z/rar) and
                   download+extract them; links that require manual login
                   (Google Drive/Baidu/OneDrive without a direct token) are
                   logged as manual_required instead of being downloaded

Supports resume (HTTP Range), retries with backoff, checksum-based dedup,
parallel downloads across datasets, and structured logging.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import os
import re
import shutil
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from tqdm import tqdm

# Kaggle's GCS-backed downloads can hang on a dead connection without ever
# raising (no per-socket timeout is set deep in its HTTP client). A global
# default timeout turns a silent hang into a socket.timeout we can retry.
socket.setdefaulttimeout(180)

from common import (
    REPO_ROOT,
    METADATA_DIR,
    DedupIndex,
    extract_archive,
    log,
    log_event,
    retry,
)
from sources import SOURCES

ARCHIVE_EXT = (".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar", ".gz")
MANUAL_HOST_HINTS = ("drive.google.com", "pan.baidu.com", "1drv.ms", "onedrive.live.com")


@retry(times=4, backoff=2.0, exceptions=(requests.RequestException,))
def _head_or_get(url: str, **kwargs):
    return requests.get(url, stream=True, timeout=30, **kwargs)


def download_file(url: str, dest: Path, dataset_id: str) -> bool:
    """Download with resume support (HTTP Range) and a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    resume_byte_pos = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={resume_byte_pos}-"} if resume_byte_pos else {}

    try:
        resp = _head_or_get(url, headers=headers)
        if resp.status_code == 416:
            tmp.rename(dest)
            return True
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Download failed for %s: %s", url, exc)
        log_event(dataset_id, "website", url, "failed", str(exc))
        return False

    total = int(resp.headers.get("content-length", 0)) + resume_byte_pos
    mode = "ab" if resume_byte_pos else "wb"
    with open(tmp, mode) as f, tqdm(
        total=total or None, initial=resume_byte_pos, unit="B", unit_scale=True,
        desc=dest.name,
    ) as bar:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))

    tmp.rename(dest)
    log_event(dataset_id, "website", url, "success", f"saved to {dest}")
    return True


def find_archive_links(page_url: str) -> tuple[list[str], list[str]]:
    """Return (direct_archive_links, manual_login_links) found on a page."""
    from bs4 import BeautifulSoup

    direct, manual = [], []
    try:
        resp = requests.get(page_url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Could not fetch %s: %s", page_url, exc)
        return direct, manual

    soup = BeautifulSoup(resp.text, "html.parser")
    for a in soup.find_all("a", href=True):
        href = urljoin(page_url, a["href"])
        host = urlparse(href).netloc
        if any(hint in host for hint in MANUAL_HOST_HINTS):
            manual.append(href)
        elif href.lower().endswith(ARCHIVE_EXT):
            direct.append(href)
    return direct, manual


def handle_website(entry: dict, dest_root: Path) -> str:
    dest_dir = dest_root / entry["dest_dir"]
    direct, manual = find_archive_links(entry["source_url"])

    if not direct and not manual:
        log_event(entry["id"], "website", entry["source_url"], "no_links_found")
        log.warning("[%s] No archive or known-host links found on page", entry["id"])
        return "no_links_found"

    for link in manual:
        log_event(entry["id"], "website", link, "manual_required",
                   "Requires manual login/consent (Google Drive/Baidu/OneDrive)")
        log.warning("[%s] Manual download required: %s", entry["id"], link)

    ok_any = False
    for link in direct:
        fname = os.path.basename(urlparse(link).path) or f"{entry['id']}.zip"
        dest_file = dest_dir / fname
        if dest_file.exists():
            log.info("[%s] Already downloaded: %s", entry["id"], fname)
            ok_any = True
            continue
        if download_file(link, dest_file, entry["id"]):
            ok_any = True
            if dest_file.suffix.lower() in (".zip", ".tar", ".gz", ".tgz", ".7z", ".rar"):
                extract_archive(dest_file, dest_dir)

    if ok_any:
        return "success" if not manual else "partial_manual_required"
    return "failed" if not manual else "manual_required"


def _kaggle_credentials_present() -> bool:
    """Kaggle's client supports three auth methods, checked in this order by
    api.authenticate(): KAGGLE_API_TOKEN env var, ~/.kaggle/access_token file
    (new token-based auth), then ~/.kaggle/kaggle.json / KAGGLE_USERNAME+KAGGLE_KEY
    (legacy username+key auth)."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if (Path.home() / ".kaggle" / "access_token").exists():
        return True
    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return False


@retry(times=3, backoff=2.0, exceptions=(Exception,))
def _kaggle_download_with_retry(slug: str, dest_dir: Path):
    # Stray partial zips from a previous stalled attempt confuse Kaggle's
    # own resume logic; clear them before each retry.
    for leftover in dest_dir.glob("*.zip"):
        leftover.unlink()

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(dest_dir), unzip=True, quiet=False)


def handle_kaggle(entry: dict, dest_root: Path) -> str:
    if not _kaggle_credentials_present():
        log_event(entry["id"], "kaggle", entry["source_url"], "credentials_required")
        log.error(
            "[%s] Missing Kaggle credentials (~/.kaggle/access_token, "
            "~/.kaggle/kaggle.json, or KAGGLE_API_TOKEN/KAGGLE_USERNAME+KAGGLE_KEY env vars)",
            entry["id"],
        )
        return "credentials_required"

    dest_dir = dest_root / entry["dest_dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        _kaggle_download_with_retry(entry["kaggle_slug"], dest_dir)
        log_event(entry["id"], "kaggle", entry["source_url"], "success", f"saved to {dest_dir}")
        return "success"
    except Exception as exc:  # noqa: BLE001
        log.error("[%s] Kaggle download failed: %s", entry["id"], exc)
        log_event(entry["id"], "kaggle", entry["source_url"], "failed", str(exc))
        return "failed"


@retry(times=4, backoff=2.0, exceptions=(Exception,))
def _snapshot_download_with_retry(**kwargs):
    from huggingface_hub import snapshot_download

    return snapshot_download(**kwargs)


def handle_huggingface(entry: dict, dest_root: Path) -> str:
    dest_dir = dest_root / entry["dest_dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    try:
        local_path = _snapshot_download_with_retry(
            repo_id=entry["hf_repo"], repo_type="dataset", local_dir=str(dest_dir),
        )
        log_event(entry["id"], "huggingface", entry["source_url"], "success", local_path)
        return "success"
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        status = "auth_required" if "401" in msg or "gated" in msg.lower() else "failed"
        log.error("[%s] HuggingFace download failed: %s", entry["id"], exc)
        log_event(entry["id"], "huggingface", entry["source_url"], status, msg)
        return status


def handle_roboflow(entry: dict, dest_root: Path) -> str:
    """Metadata-only by default. Set ROBOFLOW_API_KEY + pass explicit dataset
    slugs (workspace/project) via the ROBOFLOW_DATASETS env var, comma separated,
    to actually download specific public datasets via the Roboflow API."""
    csv_path = METADATA_DIR / "roboflow_datasets.csv"
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["search_url", "note"])
        writer.writerow([entry["source_url"], "search page - specific dataset slugs not yet resolved"])

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    slugs = [s for s in os.environ.get("ROBOFLOW_DATASETS", "").split(",") if s]
    if not api_key or not slugs:
        log_event(entry["id"], "roboflow", entry["source_url"], "metadata_only",
                   "No ROBOFLOW_API_KEY/ROBOFLOW_DATASETS set; recorded search URL only")
        return "metadata_only"

    dest_dir = dest_root / entry["dest_dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    ok_any = False
    for slug in slugs:
        try:
            workspace, project = slug.split("/")
            from roboflow import Roboflow

            rf = Roboflow(api_key=api_key)
            ds = rf.workspace(workspace).project(project).version(1).download("coco", location=str(dest_dir / project))
            log_event(entry["id"], "roboflow", entry["source_url"], "success", str(ds))
            ok_any = True
        except Exception as exc:  # noqa: BLE001
            log.error("[%s] Roboflow project %s failed: %s", entry["id"], slug, exc)
            log_event(entry["id"], "roboflow", entry["source_url"], "failed", f"{slug}: {exc}")
    return "success" if ok_any else "failed"


HANDLERS = {
    "kaggle": handle_kaggle,
    "huggingface": handle_huggingface,
    "roboflow": handle_roboflow,
    "website": handle_website,
}


def process_entry(entry: dict, dest_root: Path) -> dict:
    log.info("=== Processing %s (%s) ===", entry["id"], entry["source_type"])
    status = HANDLERS[entry["source_type"]](entry, dest_root)
    return {"id": entry["id"], "status": status}


def dedup_pass(dest_root: Path):
    """Remove duplicate files (by sha256) across the whole datasets/ tree."""
    index = DedupIndex()
    removed = 0
    for category_dir in dest_root.iterdir():
        if not category_dir.is_dir() or category_dir.name in ("metadata", "scripts"):
            continue
        for path in category_dir.rglob("*"):
            if path.is_file() and index.is_duplicate(path):
                log.info("Removing duplicate file: %s", path)
                path.unlink()
                removed += 1
    index.save()
    log.info("Dedup pass complete. Removed %d duplicate files.", removed)


def main():
    parser = argparse.ArgumentParser(description="Download all industrial-vision datasets")
    parser.add_argument("--workers", type=int, default=4, help="parallel dataset downloads")
    parser.add_argument("--only", nargs="*", help="restrict to specific dataset ids")
    parser.add_argument("--skip-dedup", action="store_true")
    args = parser.parse_args()

    dest_root = REPO_ROOT
    entries = [e for e in SOURCES if not args.only or e["id"] in args.only]

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_entry, e, dest_root): e for e in entries}
        for fut in cf.as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                entry = futures[fut]
                log.error("[%s] Unhandled exception: %s", entry["id"], exc)
                results.append({"id": entry["id"], "status": "error"})

    if not args.skip_dedup:
        dedup_pass(dest_root)

    log.info("=== Summary ===")
    for r in results:
        log.info("%s: %s", r["id"], r["status"])


if __name__ == "__main__":
    main()
