"""End-to-end validation of Stages A and B on a video with known ground truth."""
import csv
import os
import stat

import numpy as np
import pytest

from uwinspect.checkpoint_inspect import inspect_checkpoint
from uwinspect.config import PipelineConfig
from uwinspect.provenance import read_json
from uwinspect.stage_a_ingest import ingest, verify
from uwinspect.stage_b_quality import analyze
from uwinspect.synthetic import GROUND_TRUTH, make_synthetic_video


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    video = work / "synthetic.mp4"
    make_synthetic_video(video)
    root = ingest(video, work / "inspections", PipelineConfig(), inspection_id="insp_test")
    result = analyze(root, PipelineConfig(), export_raw_clips=True)
    return root, result


def _rows(root):
    with open(root / "metrics" / "frame_quality.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_stage_a_evidence(processed):
    root, _ = processed
    steps = read_json(root / "manifests" / "processing.json")["steps"]
    a = steps[0]
    assert a["step"] == "stage_a_ingest" and a["all_checks_passed"], a["checks"]
    original = next((root / "original").iterdir())
    assert not os.stat(original).st_mode & stat.S_IWRITE       # read-only evidence
    assert verify(root)["unchanged"]
    with open(root / "metadata" / "frame_index.csv", encoding="utf-8") as fh:
        idx = list(csv.DictReader(fh))
    assert len(idx) == GROUND_TRUTH["n_frames"]
    t = np.array([float(r["pts_time"]) for r in idx])
    assert np.allclose(np.diff(t), 1 / GROUND_TRUTH["fps"], atol=1e-3)


def test_ingest_never_overwrites(processed, tmp_path):
    root, _ = processed
    with pytest.raises(FileExistsError):
        ingest(next((root / "original").iterdir()), root.parent, inspection_id=root.name)


def test_stage_b_checks_pass(processed):
    _, result = processed
    failed = [c for c in result["checks"] if not c["passed"]]
    assert not failed, failed


def test_hard_cuts_found(processed):
    _, result = processed
    starts = {c["start_frame"] for c in result["clips"] if c["start_reason"] == "hard_cut"}
    for cut in GROUND_TRUTH["hard_cuts"]:
        assert any(abs(cut - s) <= 1 for s in starts), (cut, starts)
    # no spurious cut inside the slowly panning scene A
    assert not any(5 < s < 88 for s in starts)


def test_blur_duplicates_exposure_flagged(processed):
    root, _ = processed
    rows = _rows(root)
    flag = lambda name, i: rows[i][name] == "True"  # noqa: E731
    blur_hits = np.mean([flag("blurred", i) for i in GROUND_TRUTH["blurred"]])
    dup_hits = np.mean([flag("duplicate", i) for i in GROUND_TRUTH["duplicates"]])
    dark_hits = np.mean([flag("underexposed", i) for i in GROUND_TRUTH["underexposed"]])
    sharp_false = np.mean([flag("blurred", i) for i in range(10, 85)])
    assert blur_hits >= 0.9 and dup_hits == 1.0 and dark_hits == 1.0
    assert sharp_false <= 0.05


def test_casts_and_conditions(processed):
    _, result = processed
    clips = result["clips"]
    first = clips[0]
    assert first["dominant_cast"] == GROUND_TRUTH["scene_casts"]["A"]
    scene_b = next(c for c in clips if c["start_frame"] in (109, 110, 111))
    assert scene_b["dominant_cast"] == GROUND_TRUTH["scene_casts"]["B"]
    assert first["flag_fraction"]["hazy"] > 0.9          # veiled, low-contrast scene A
    last = clips[-1]
    # neutral grey plate: high dark channel but high contrast -> must NOT be called hazy
    assert last["flag_fraction"]["hazy"] == 0.0
    assert last["dominant_cast"] == "neutral" and last["condition"] == "clear"
    assert last["initial_branch_hint"] == "original"
    dark = next(c for c in clips if c["start_frame"] in (199, 200, 201))
    assert dark["condition"] == "poor_capture"


def test_keyframes_and_raw_branch_exported(processed):
    root, result = processed
    for clip in result["clips"]:
        assert clip["keyframe_files"], clip["clip_id"]
        for kf in clip["keyframe_files"]:
            assert (root / kf).is_file()
        # keyframes avoid blurred / duplicate frames whenever usable frames exist
        assert not set(clip["keyframes"]) & set(GROUND_TRUTH["blurred"] + GROUND_TRUTH["duplicates"])
        raw = clip["raw_branch"]
        assert raw["type"] == "ffv1_lossless" and (root / raw["video"]).is_file()


def test_raw_branch_is_lossless(processed):
    """FFV1 clip frames must be bit-identical to the decoded evidence frames."""
    from uwinspect import video_io
    root, result = processed
    src = read_json(root / "metadata" / "source.json")
    clip = result["clips"][0]
    orig = {i: f.copy() for i, f in video_io.VideoDecoder(
        root / src["original_relpath"], src["video"]["width"], src["video"]["height"],
        src["video"]["stream_index"]) if i < 20}
    raw = clip["raw_branch"]
    info, _ = video_io.summarize(video_io.probe(root / raw["video"]))
    for j, frame in video_io.VideoDecoder(root / raw["video"], info.width, info.height,
                                          info.stream_index):
        if j >= 20:
            break
        assert np.array_equal(frame, orig[raw["frames"][0] + j])


def test_checkpoint_inspector_refuses_unknown_globals(tmp_path):
    import pickle
    import zipfile

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    p = tmp_path / "evil.pth"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("evil/data.pkl", pickle.dumps({"x": Evil()}))
    rep = inspect_checkpoint(p)
    assert "error" in rep and "refused" in rep["error"]
