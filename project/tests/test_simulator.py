"""Virtual ROV: dynamics and rendering on a small synthetic COLMAP scene (no local data needed)."""
import json

import numpy as np
import pytest

pycolmap = pytest.importorskip("pycolmap")

from uwinspect.acquisition.simulator import VirtualROV  # noqa: E402


def _scene(tmp_path):
    rec = pycolmap.Reconstruction()
    cam = pycolmap.Camera.create_from_model_name(1, "SIMPLE_PINHOLE", 500.0, 640, 480)
    rec.add_camera_with_trivial_rig(cam)
    rng = np.random.default_rng(0)
    for i in range(400):                               # a wall of points 5 units in front of the cameras
        rec.add_point3D(np.array([rng.uniform(-3, 3), rng.uniform(-2, 2), 5.0]), pycolmap.Track(),
                        np.array([120, 160, 90], np.uint8))
    for k in range(5):
        im = pycolmap.Image(name=f"k{k:04d}.jpg", camera_id=1, image_id=k + 1)
        rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([-0.5 * k, 0.0, 0.0])))
    (tmp_path / "sparse" / "0").mkdir(parents=True)
    rec.write(str(tmp_path / "sparse" / "0"))
    (tmp_path / "recon.json").write_text(json.dumps({"models": [{"id": 0}], "keyframes": 5}))
    return tmp_path


def test_dynamics_render_and_nearest_keyframe(tmp_path):
    try:
        d = _scene(tmp_path)
        rov = VirtualROV(d, width=320)
    except Exception as exc:                            # pycolmap API differences between versions
        pytest.skip(f"cannot build a synthetic scene with this pycolmap: {exc}")
    img = rov.render()
    assert img.shape == (240, 320, 3) and (img != img[0, 0]).any()     # the wall is visible
    p0 = rov.state.pos.copy()
    for _ in range(30):
        rov.step({"surge": 1}, 0.1)
    moved = rov.state.pos - p0
    assert moved[2] > 0 and abs(moved[0]) < 1e-6        # forward = along the camera's viewing axis
    v = np.linalg.norm(rov.state.vel)
    for _ in range(50):
        rov.step({}, 0.1)
    assert np.linalg.norm(rov.state.vel) < 0.05 * v      # drag brings it to rest
    for _ in range(10):
        rov.step({"yaw": 1}, 0.1)
    assert 0 < rov.telemetry()["heading_deg"] < 360 and rov.telemetry()["source"] == "simulator"
    name, dist = rov.nearest_keyframe()
    assert name.startswith("k") and dist >= 0
    assert rov.minimap().shape == (260, 260, 3)
