"""Does enhancement help 3D reconstruction of real ROV inspection video? (CPU, restart-safe)

    python scripts/run_recon_study.py        (log: D:/FYP/.cache/recon_study.log)

Five 30-s segments of real ROV hull footage (biofouling_mannix vessel1 / vessel2), each reconstructed from the
SAME keyframe times with three versions of the frames: original, conservative, conservative fusion (the CPU
branches). Measured per run: registered keyframes, 3D points, mean reprojection error, track length, number
of separate models. Paired comparison over segments; no ground truth exists, so "better" means more of the
video is registered into one consistent model with low reprojection error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA, WORKSPACE  # noqa: E402
from uwinspect.recon import sfm  # noqa: E402

V = DATA / "external" / "biofouling_mannix" / "raw"
SEGMENTS = [("vessel1", "2.mkv", 60), ("vessel1", "3.mkv", 60), ("vessel1", "5.mkv", 120),
            ("vessel2", "2.mkv", 60), ("vessel2", "3.mkv", 120)]
VERSIONS = [None, "conservative", "conservative_fusion"]
OUT = WORKSPACE / "recon"


def main():
    rows = []
    for vessel, f, start in SEGMENTS:
        for ver in VERSIONS:
            d = OUT / f"{vessel}_{Path(f).stem}_s{start}_{ver or 'original'}"
            if (d / "recon.json").is_file():
                r = json.loads((d / "recon.json").read_text())
            else:
                print(f"=== {d.name}", flush=True)
                try:
                    r = sfm.run(V / vessel / f, d, start, 30, ver)
                except Exception as exc:
                    print(f"WARNING: {d.name} failed: {exc!r}", flush=True)
                    continue
            m = r["models"][0] if r["models"] else {}
            rows.append({"segment": f"{vessel}/{f}@{start}s", "version": ver or "original", "keyframes": r["keyframes"],
                         "registered_largest": m.get("registered", 0), "models": len(r["models"]),
                         "points": m.get("points", 0), "reproj_px": m.get("mean_reprojection_error_px"),
                         "track_len": m.get("mean_track_length")})
    (OUT / "recon_study.json").write_text(json.dumps(rows, indent=1))
    print("=== recon study done", flush=True)


if __name__ == "__main__":
    main()
