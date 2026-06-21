#!/usr/bin/env python3
"""Generate metadata/datasets.csv and metadata/file_inventory.csv by scanning
the datasets/ tree, and print figures used to fill in README.md."""
from __future__ import annotations

import csv
from pathlib import Path

from common import REPO_ROOT, METADATA_DIR, human_size, log, sha256_file
from sources import SOURCES

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def scan_dataset(dest_dir: Path):
    files = [p for p in dest_dir.rglob("*") if p.is_file()] if dest_dir.exists() else []
    total_size = sum(p.stat().st_size for p in files)
    image_count = sum(1 for p in files if p.suffix.lower() in IMAGE_EXT)
    return files, total_size, image_count


def main():
    dest_root = REPO_ROOT
    datasets_rows = []
    inventory_rows = []

    grand_total_size = 0
    grand_total_images = 0

    for entry in SOURCES:
        dest_dir = dest_root / entry["dest_dir"]
        files, total_size, image_count = scan_dataset(dest_dir)
        status = "downloaded" if files else "not_downloaded"

        datasets_rows.append({
            "id": entry["id"],
            "name": entry["name"],
            "category": entry["category"],
            "source_type": entry["source_type"],
            "source_url": entry["source_url"],
            "num_files": len(files),
            "image_count": image_count,
            "total_size_bytes": total_size,
            "total_size_human": human_size(total_size),
            "status": status,
        })

        for p in files:
            inventory_rows.append({
                "dataset_id": entry["id"],
                "path": str(p.relative_to(dest_root)),
                "size_bytes": p.stat().st_size,
                "extension": p.suffix.lower(),
                "sha256": sha256_file(p),
            })

        grand_total_size += total_size
        grand_total_images += image_count

    with open(METADATA_DIR / "datasets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(datasets_rows[0].keys()))
        writer.writeheader()
        writer.writerows(datasets_rows)

    with open(METADATA_DIR / "file_inventory.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["dataset_id", "path", "size_bytes", "extension", "sha256"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(inventory_rows)

    log.info("Wrote metadata/datasets.csv (%d datasets)", len(datasets_rows))
    log.info("Wrote metadata/file_inventory.csv (%d files)", len(inventory_rows))
    log.info("Grand total size: %s", human_size(grand_total_size))
    log.info("Grand total images: %d", grand_total_images)


if __name__ == "__main__":
    main()
