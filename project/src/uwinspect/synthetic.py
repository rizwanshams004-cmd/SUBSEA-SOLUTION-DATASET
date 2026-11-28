"""Synthetic test video with KNOWN ground truth, used to validate Stages A-B.

Real dive footage has no labels for "this frame is blurred" or "a cut happens
here", so the detectors are first checked on a video whose events are known:

  frames   0- 89  scene A: textured plate with a thin 'crack', cyan-green cast,
                  slow pan (2 px/frame)
  frames  90-104  scene A, Gaussian-blurred (sigma 4)           -> blurred
  frames 105-109  exact repeats of frame 104                     -> duplicate
  frame  110      HARD CUT to scene B (blue cast)
  frames 200-259  scene B underexposed (x0.12)                   -> underexposed
  frame  260      HARD CUT to scene C (neutral, high contrast)
  frames 260-299  scene C
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, N = 640, 360, 30, 300
GROUND_TRUTH = {
    "n_frames": N, "fps": FPS,
    "hard_cuts": [110, 260],
    "blurred": list(range(90, 105)),
    "duplicates": list(range(106, 110)),  # 105 is the first copy of 104's content
    "underexposed": list(range(200, 260)),
    "scene_casts": {"A": "cyan_blue_green", "B": "blue", "C": "neutral"},
}


def _texture(rng: np.random.Generator, w: int, h: int, scale: int) -> np.ndarray:
    base = rng.random((h // scale + 2, w // scale + 2)).astype(np.float32)
    tex = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.random((h, w)).astype(np.float32)
    tex = 0.75 * tex + 0.25 * cv2.GaussianBlur(fine, (0, 0), 1.0)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    img = np.dstack([tex, tex, tex])
    pts = np.array([[w * 0.2, h * 0.3], [w * 0.35, h * 0.45], [w * 0.5, h * 0.42],
                    [w * 0.7, h * 0.6]], np.int32)
    cv2.polylines(img, [pts], False, (0.05, 0.05, 0.05), 2, cv2.LINE_AA)  # the "crack"
    return img


def _cast(img: np.ndarray, gains_bgr, veil_bgr, contrast: float) -> np.ndarray:
    out = (img - 0.5) * contrast + 0.5
    out = out * np.array(gains_bgr, np.float32) + np.array(veil_bgr, np.float32)
    return np.clip(out, 0, 1)


def make_synthetic_video(path: str | Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    tex_a = _texture(rng, W + 400, H, 24)
    tex_b = _texture(rng, W, H, 8)
    tex_c = _texture(rng, W, H, 40)
    frames = []
    for i in range(N):
        if i < 110:
            x = 2 * min(i, 104)
            f = _cast(tex_a[:, x:x + W], (0.85, 0.95, 0.30), (0.10, 0.15, 0.02), 0.6)
            if 90 <= i:
                f = cv2.GaussianBlur(f, (0, 0), 4.0)
        elif i < 260:
            f = _cast(tex_b, (1.00, 0.55, 0.20), (0.15, 0.05, 0.0), 0.7)
            if i >= 200:
                f = f * 0.12
        else:
            f = _cast(tex_c, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), 1.0)
        frames.append((f * 255).round().astype(np.uint8))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "12",
           "-preset", "medium", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the synthetic video")
    return GROUND_TRUTH
