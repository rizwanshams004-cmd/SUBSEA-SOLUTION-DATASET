"""Evidence integrity and audit trail: hashing, JSON I/O and the processing manifest.

Every processed output must be traceable to: source video hash, frame number,
timestamp, processing step, software versions and parameters (approach report,
"Main Risks and Safeguards").
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "uwinspect.manifest/1"


def file_hash(path: str | Path, algorithm: str = "sha256", chunk: int = 8 << 20) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)  # atomic on the same volume: no half-written manifests


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def software_versions() -> dict[str, str]:
    import cv2
    import numpy as np
    from . import __version__
    versions = {
        "uwinspect": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
        versions["ffmpeg"] = out.stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        versions["ffmpeg"] = "not found"
    return versions


class Manifest:
    """Append-only processing record stored at <inspection>/manifests/processing.json."""

    def __init__(self, inspection_root: str | Path):
        self.root = Path(inspection_root)
        self.path = self.root / "manifests" / "processing.json"
        if self.path.exists():
            self.data = read_json(self.path)
        else:
            self.data = {
                "schema": MANIFEST_SCHEMA,
                "inspection_id": self.root.name,
                "created_utc": utc_now(),
                "software": software_versions(),
                "source": {},
                "steps": [],
            }

    def set_source(self, **info: Any) -> None:
        self.data["source"].update(info)

    def add_step(self, name: str, params: dict[str, Any], outputs: list[str | Path],
                 checks: list[dict[str, Any]], started_utc: str, notes: str = "") -> dict[str, Any]:
        record = {
            "step": name,
            "started_utc": started_utc,
            "finished_utc": utc_now(),
            "software": software_versions(),
            "params": params,
            "outputs": [self._describe_output(p) for p in outputs],
            "checks": checks,
            "all_checks_passed": all(c["passed"] for c in checks),
            "notes": notes,
        }
        self.data["steps"].append(record)
        self.save()
        return record

    def _describe_output(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        rel = p.relative_to(self.root).as_posix() if p.is_absolute() else p.as_posix()
        full = self.root / rel
        entry: dict[str, Any] = {"path": rel}
        if full.is_file():
            entry["sha256"] = file_hash(full)
            entry["bytes"] = full.stat().st_size
        return entry

    def save(self) -> None:
        write_json(self.path, self.data)


def check(name: str, passed: bool, detail: str = "", **values: Any) -> dict[str, Any]:
    """Uniform record for an acceptance check."""
    return {"name": name, "passed": bool(passed), "detail": detail, **values}
