"""Acquisition: sources, simulated telemetry, recorder (synthetic video, no camera needed)."""
import csv
import json

import cv2
import numpy as np

from uwinspect.acquisition.recorder import record
from uwinspect.acquisition.sources import FileSource, StreamSource, WebcamSource, open_source
from uwinspect.acquisition.telemetry import SimulatedTelemetry


def _video(path, n=60, fps=20):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(n):
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        w.write(img)
    w.release()


def test_open_source_dispatch(tmp_path):
    assert isinstance(open_source("0"), WebcamSource)
    assert isinstance(open_source("rtsp://192.168.2.2:8554/cam"), StreamSource)
    assert isinstance(open_source(str(tmp_path / "x.mp4")), FileSource)


def test_file_source_times_stride_and_resize(tmp_path):
    v = tmp_path / "v.mp4"
    _video(v)
    fr = list(FileSource(v, stride=2, max_width=80).frames())
    assert len(fr) == 30 and fr[0].image.shape == (60, 80, 3)
    ts = [f.t for f in fr]
    assert ts[0] >= 0 and all(b > a for a, b in zip(ts, ts[1:]))
    assert abs((ts[1] - ts[0]) - 0.1) < 0.02            # every 2nd frame at 20 fps


def test_simulated_telemetry_is_seeded_and_labelled():
    a, b = SimulatedTelemetry(3), SimulatedTelemetry(3)
    s = a.at(120.0)
    assert s == b.at(120.0) and s.source == "simulated"
    assert 0 <= s.heading_deg < 360 and s.depth_m > 0 and a.at(-1).depth_m == 0


def test_recorder_segments_with_timestamps_and_telemetry(tmp_path):
    v = tmp_path / "v.mp4"
    _video(v, n=60, fps=20)                              # 3 s
    segs = record(FileSource(v), tmp_path / "rec", seconds=10, segment_s=1.0, telemetry=SimulatedTelemetry(),
                  name="dive", progress=lambda *_: None)
    assert len(segs) == 3
    meta = json.loads(segs[0].with_suffix(".json").read_text())
    assert meta["frames"] == 20 and meta["gaps_over_3x_median"] == 0 and meta["telemetry"] == "simulated"
    rows = list(csv.DictReader(open(tmp_path / "rec" / "dive_000_frames.csv")))
    assert len(rows) == 20 and rows[0]["source"] == "simulated"
    cap = cv2.VideoCapture(str(segs[0]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20 and abs(cap.get(cv2.CAP_PROP_FPS) - 20) < 0.5
