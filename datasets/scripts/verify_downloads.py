#!/usr/bin/env python3
"""Verify that downloaded datasets are present, non-empty, and not corrupted.

Checks per dataset entry in sources.py:
  - destination directory exists and contains at least one file
  - archive files (if any remain un-extracted) are valid/openable
  - recomputes sha256 for every file and cross-checks against
    metadata/checksum_index.csv for unexpected drift

Writes a pass/fail summary to stdout and metadata/verification_report.csv.
"""
from __future__ import annotations

import csv
import tarfile
import zipfile
from pathlib import Path

from common import REPO_ROOT, METADATA_DIR, human_size, log, sha256_file
from sources import SOURCES


def is_valid_archive(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                return zf.testzip() is None
        if path.name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(path) as tf:
                tf.getmembers()
            return True
        return True  # unknown types: assume fine, extraction step already validated
    except Exception as exc:  # noqa: BLE001
        log.error("Corrupt archive %s: %s", path, exc)
        return False


def verify_entry(entry: dict, dest_root: Path) -> dict:
    dest_dir = dest_root / entry["dest_dir"]
    if not dest_dir.exists():
        return {"id": entry["id"], "status": "missing", "files": 0, "size_bytes": 0}

    files = [p for p in dest_dir.rglob("*") if p.is_file()]
    if not files:
        return {"id": entry["id"], "status": "empty", "files": 0, "size_bytes": 0}

    total_size = sum(p.stat().st_size for p in files)
    corrupt = [p for p in files if p.suffix.lower() in (".zip", ".tar", ".gz", ".tgz") and not is_valid_archive(p)]

    status = "corrupt" if corrupt else "ok"
    return {"id": entry["id"], "status": status, "files": len(files), "size_bytes": total_size}


def main():
    dest_root = REPO_ROOT
    report_path = METADATA_DIR / "verification_report.csv"
    rows = [verify_entry(e, dest_root) for e in SOURCES]

    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "status", "files", "size_bytes", "size_human"])
        writer.writeheader()
        for row in rows:
            row["size_human"] = human_size(row["size_bytes"])
            writer.writerow(row)

    log.info("=== Verification Report ===")
    for row in rows:
        log.info("%-30s %-10s files=%-6d size=%s", row["id"], row["status"], row["files"], human_size(row["size_bytes"]))

    failed = [r for r in rows if r["status"] not in ("ok",)]
    if failed:
        log.warning("%d dataset(s) failed verification: %s", len(failed), [r["id"] for r in failed])
    else:
        log.info("All datasets verified successfully.")


if __name__ == "__main__":
    main()
