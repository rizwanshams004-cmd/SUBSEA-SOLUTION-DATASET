"""Sliding temporal window: order, reflection at clip boundaries, memory bound."""
import numpy as np
import pytest

from uwinspect.enhance.windowing import SlidingWindow


def _run(n, r):
    w = SlidingWindow(r)
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(n)]
    out = []
    for i, f in enumerate(frames):
        out += [(idx, [int(x[0, 0, 0]) for x in win]) for idx, _, win in w.push(100 + i, f)]
    out += [(idx, [int(x[0, 0, 0]) for x in win]) for idx, _, win in w.flush()]
    return out


def test_every_frame_emitted_once_in_order():
    out = _run(10, 1)
    assert [i for i, _ in out] == list(range(100, 110))


def test_reflection_at_boundaries_radius_1():
    out = dict(_run(5, 1))
    assert out[100] == [1, 0, 1]      # t-1 reflected to t+1 at the first frame
    assert out[102] == [1, 2, 3]
    assert out[104] == [3, 4, 3]      # t+1 reflected to t-1 at the last frame


def test_reflection_radius_2_and_tiny_clips():
    out = dict(_run(6, 2))
    assert out[100] == [2, 1, 0, 1, 2]
    assert out[105] == [3, 4, 5, 4, 3]
    assert dict(_run(1, 1))[100] == [0, 0, 0]
    assert dict(_run(2, 1)) == {100: [1, 0, 1], 101: [0, 1, 0]}


def test_memory_is_bounded():
    w = SlidingWindow(1)
    for i in range(500):
        list(w.push(i, np.zeros((1, 1, 3), np.uint8)))
    assert len(w.buf) <= 5
