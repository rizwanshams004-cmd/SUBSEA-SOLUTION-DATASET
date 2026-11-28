"""Build a short demo 'ROV-like' video from real underwater photographs.

There is no ROV footage yet, so real underwater stills (figures from the
literature PDFs, used locally for testing only) are turned into video by a slow
virtual camera pan and zoom. Each still becomes one scene, and the change of
still is a real scene cut.

This is a DEMO input: real colour casts, haze and textures, but synthetic
motion. It is not a substitute for real dive footage in Stage E.

usage: python scripts/make_demo_from_stills.py OUT.mp4 IMG1 IMG2 ... [--seconds 3]
"""
from __future__ import annotations

import argparse
import subprocess

import cv2
import numpy as np


def pan_frames(img: np.ndarray, n: int, w: int, h: int, seed: int):
    rng = np.random.default_rng(seed)
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih) * 1.25          # room to move
    big = cv2.resize(img, (round(iw * scale), round(ih * scale)), interpolation=cv2.INTER_CUBIC)
    bh, bw = big.shape[:2]
    x0, y0 = rng.uniform(0, bw - w), rng.uniform(0, bh - h)
    x1, y1 = rng.uniform(0, bw - w), rng.uniform(0, bh - h)
    for i in range(n):
        t = i / max(1, n - 1)
        t = 0.5 - 0.5 * np.cos(np.pi * t)          # smooth start/stop like a pilot
        m = np.float32([[1, 0, -(x0 + (x1 - x0) * t)], [0, 1, -(y0 + (y1 - y0) * t)]])
        yield cv2.warpAffine(big, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="640x480")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, path in enumerate(a.images):
        img = cv2.imread(path)
        if img is None:
            raise SystemExit(f"cannot read {path}")
        for f in pan_frames(img, round(a.seconds * a.fps), w, h, seed=k):
            proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
