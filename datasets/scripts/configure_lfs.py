#!/usr/bin/env python3
"""Scan the repo for files larger than 50 MB and register them with Git LFS
via `git lfs track`, writing/updating .gitattributes. Run after downloads
finish and before `git add` / `git commit`.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from common import REPO_ROOT, log

THRESHOLD_BYTES = 50 * 1024 * 1024


def main():
    repo_root = REPO_ROOT.parent  # repo root is the parent of datasets/
    big_files = [
        p for p in repo_root.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.stat().st_size > THRESHOLD_BYTES
    ]

    if not big_files:
        log.info("No files larger than 50 MB found. Nothing to track with LFS.")
        return

    patterns = sorted({p.relative_to(repo_root).as_posix() for p in big_files})
    for pattern in patterns:
        subprocess.run(["git", "lfs", "track", pattern], cwd=repo_root, check=True)
        log.info("git lfs track: %s", pattern)

    log.info("Tracked %d large file(s) with Git LFS. Review .gitattributes before committing.", len(patterns))


if __name__ == "__main__":
    main()
