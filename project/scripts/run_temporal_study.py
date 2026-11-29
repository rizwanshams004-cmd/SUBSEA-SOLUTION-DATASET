"""Temporal-consistency study on REAL underwater video (UVE-38K Part I).

For every video:
  1. frames -> lossless FFV1 video (first --frames frames, resized to --width)
  2. Stage A + B   (`uwinspect run`: evidence copy, clips, conditions)
  3. Stage C       (`uwinspect enhance`: all branches + the clip-level SELECTIVE choice)
  4. Stage E       RAFT warping error, temporal LPIPS, SIFT inliers, PSNR/SSIM vs reference
Then one summary table over all videos -> DATA_ROOT/workspace/stage_e/temporal_uve38k/

    python scripts/run_temporal_study.py [--frames 150] [--width 960]

Needs: scripts/download_datasets.py uve38k_part1, scripts/setup_third_party.py, a GPU.
Videos are downscaled to --width to bound run time; this is recorded in the summary.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import DATA, WORKSPACE, use_data_drive_for_caches  # noqa: E402

VIDEOS = ["coral", "cuttlefish", "dive", "marine_ranching_4", "shark"]


def frame_dir(prefix: str, name: str) -> Path | None:
    base = DATA / "uve38k_part1" / f"{prefix}_{name}"
    dirs = [d for d in [base, *base.rglob("*")] if d.is_dir() and (any(d.glob("*.jpg")) or any(d.glob("*.png")))]
    return sorted(dirs, key=lambda d: -len(list(d.iterdir())))[0] if dirs else None


def frames_to_video(src: Path, out: Path, n: int, width: int, fps: int = 30) -> None:
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".png"))[:n]
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    W = min(width, w) // 2 * 2
    H = round(h * W / w) // 2 * 2
    part = out.with_name(out.stem + ".part.mkv")  # renamed only when complete (power-cut safe)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", str(part)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in files:
        img = cv2.imread(str(f))
        proc.stdin.write(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")
    part.replace(out)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):   # Windows console: print arrows/Greek letters safely
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--videos", nargs="*", default=VIDEOS)
    a = ap.parse_args()
    use_data_drive_for_caches()
    from uwinspect.config import PipelineConfig
    from uwinspect.stage_a_ingest import ingest
    from uwinspect.stage_b_quality import analyze
    from uwinspect.stage_c_enhance import enhance
    from uwinspect.stage_e.temporal import evaluate_inspection

    out_root = WORKSPACE / "stage_e" / "temporal_uve38k"
    (out_root / "videos").mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig()
    all_rows = []
    for name in a.videos:
        raw, ref = frame_dir("raw", name), frame_dir("ref", name)
        if raw is None:
            print(f"skip {name}: frames not found (run download_datasets.py uve38k_part1)")
            continue
        video = out_root / "videos" / f"{name}.mkv"
        insp = WORKSPACE / f"uve38k_{name}"
        if video.exists():
            cap = cv2.VideoCapture(str(video))
            w_have = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
            expected = min(a.width, cv2.imread(str(next(iter(sorted(raw.glob("*.jpg")))))).shape[1]) // 2 * 2
            if w_have != expected:   # made with another --width: rebuild video and inspection
                import shutil
                import stat
                print(f"  {name}: video is {w_have} px, expected {expected} px; rebuilding")
                video.unlink()
                if insp.exists():
                    shutil.rmtree(insp, onerror=lambda f, p, _: (Path(p).chmod(stat.S_IWRITE), f(p)))
        if not video.exists():
            frames_to_video(raw, video, a.frames, a.width)
        if insp.exists() and not (insp / "selected" / "selection.json").is_file():
            # interrupted (e.g. power cut) before Stage C finished: start this video again
            import shutil
            import stat
            print(f"  {name}: incomplete inspection from an interrupted run, redoing it")
            shutil.rmtree(insp, onerror=lambda f, p, _: (Path(p).chmod(stat.S_IWRITE), f(p)))  # evidence copy is read-only
        if not insp.exists():
            ingest(video, WORKSPACE, cfg, inspection_id=insp.name)
            analyze(insp, cfg)
            enhance(insp, cfg, progress=lambda m: print("  " + m))
        done = insp / "metrics" / "temporal_structure.json"
        if done.is_file():  # already evaluated: reuse (restart-safe)
            import json
            rows = json.loads(done.read_text(encoding="utf-8"))["rows"]
            print(f"  {name}: temporal metrics already computed, reusing")
        else:
            rows = evaluate_inspection(insp, reference_dir=ref, progress=lambda m: print("  " + m))["rows"]
        for r in rows:
            all_rows.append({"video": name, **r})

    with open(out_root / "all_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    write_summary(all_rows, out_root, a)


def write_summary(rows, out_root: Path, a) -> None:
    base = {(r["video"], r["clip"]): r for r in rows if r["branch"] == "original"}
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        keys = [r["branch"]] + (["selective (Stage C choice)"] if r["selected_for_clip"] else [])
        b = base[(r["video"], r["clip"])]
        for k in keys:
            agg[k]["warp_error"].append(r["warp_error"])
            agg[k]["extra_warp"].append(r["warp_error"] - b["warp_error"])
            agg[k]["tlpips"].append(r["tlpips"])
            agg[k]["extra_tlpips"].append(r["tlpips"] - b["tlpips"])
            agg[k]["inlier_ratio_vs_original"].append(r["sift_inliers"] / max(b["sift_inliers"], 1))
            agg[k]["ref_psnr"].append(r["ref_psnr"])
            agg[k]["ref_ssim"].append(r["ref_ssim"])
    order = ["original", "conservative", "conservative_fusion", "uvenet", "uvenet_s", "undive",
             "selective (Stage C choice)"]
    m = lambda k, f: np.nanmean(agg[k][f])  # noqa: E731
    lines = [f"# Temporal consistency on real underwater video (UVE-38K Part I)", "",
             f"{len({r['video'] for r in rows})} videos, first {a.frames} frames each, width {a.width} px. "
             "Flow: RAFT-large on the ORIGINAL frames. Means over all clips.", "",
             "| branch | warp error | extra warp ↓ | tLPIPS | extra tLPIPS ↓ | SIFT inliers vs original ↑ | PSNR vs ref ↑ | SSIM vs ref ↑ | clips |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in [o for o in order if o in agg]:
        lines.append(f"| {k} | {m(k,'warp_error'):.4f} | {m(k,'extra_warp'):+.4f} | {m(k,'tlpips'):.4f} | "
                     f"{m(k,'extra_tlpips'):+.4f} | {m(k,'inlier_ratio_vs_original'):.2f}× | {m(k,'ref_psnr'):.2f} | "
                     f"{m(k,'ref_ssim'):.3f} | {len(agg[k]['warp_error'])} |")
    lines += ["", "extra = branch minus original on the same clip (positive = the method adds flicker).",
              "UnDIVE was fine-tuned on UVE-38K: its reference scores here are not leakage-free."]
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
