"""Sliding temporal window for video models (e.g. UVE-Net uses frames t-1, t, t+1).

Frames are pushed in order. A centre frame is emitted as soon as its right-hand
neighbours exist; at the clip boundaries the window is completed by REFLECTION
(t-1 := t+1 at the first frame, t+1 := t-1 at the last), as the approach report
specifies. Only 2r+1 frames are kept in memory, so 1080p clips do not exhaust RAM.
"""
from __future__ import annotations

from collections import deque
from typing import Iterator

import numpy as np


class SlidingWindow:
    def __init__(self, radius: int):
        self.r = radius
        self.buf: deque[tuple[int, np.ndarray]] = deque(maxlen=4 * radius + 1)
        self.n_pushed = 0
        self.next_center = 0  # local index (0-based within the clip) of the next centre to emit

    def _frame(self, local: int, last: int) -> np.ndarray:
        # reflect at both ends of the clip [0, last]
        if local < 0:
            local = -local
        if local > last:
            local = 2 * last - local
        local = min(max(local, 0), last)
        first_in_buf = self.n_pushed - len(self.buf)
        return self.buf[local - first_in_buf][1]

    def _emit(self, center: int, last: int):
        frames = [self._frame(center + k, last) for k in range(-self.r, self.r + 1)]
        idx, frame = self.buf[center - (self.n_pushed - len(self.buf))]
        return idx, frame, frames

    def push(self, idx: int, frame: np.ndarray) -> Iterator[tuple[int, np.ndarray, list[np.ndarray]]]:
        """Add a frame; yield (source_idx, centre_frame, window_frames) when ready."""
        self.buf.append((idx, frame))
        self.n_pushed += 1
        # centre c is ready when frame c + r has been pushed (last known = n_pushed - 1)
        while self.next_center + self.r <= self.n_pushed - 1:
            yield self._emit(self.next_center, last=10**9)  # no right boundary yet
            self.next_center += 1

    def flush(self) -> Iterator[tuple[int, np.ndarray, list[np.ndarray]]]:
        """End of clip: emit the remaining centres with right-side reflection."""
        last = self.n_pushed - 1
        while self.next_center <= last:
            yield self._emit(self.next_center, last=last)
            self.next_center += 1
