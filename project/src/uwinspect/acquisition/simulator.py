"""Virtual ROV: a controllable vehicle flying inside a reconstructed inspection scene.

  VirtualROV.step(cmd, dt)  cmd = surge, sway, heave, yaw in [-1, 1] (joystick-style, as ArduSub's MANUAL_CONTROL)
  VirtualROV.render()       camera view rendered from the 3D model (coloured SfM points, z-buffered splats)
                            with a simple underwater light model: I = J * exp(-beta * d) + B * (1 - exp(-beta * d))
  VirtualROV.nearest_keyframe()  the real recorded keyframe whose camera is closest to the vehicle (what the
                            ROV camera actually saw near this position)
  VirtualROV.telemetry()    depth, heading, pitch, roll, battery from the vehicle state (source = "simulator")

Dynamics: first-order response with linear drag per axis (speed -> command * max speed with time constant
TAU). Units are those of the reconstruction (relative, no metric scale); depth is reported in "scene units"
below the first camera. The light model's coefficients are illustrative (red attenuates fastest, as in coastal
water); they are not calibrated. Purpose: test the surface station (controls, telemetry, recording, analysis)
and present the digital twin without the physical ROV. It is not a hydrodynamic model of the BlueROV-class
vehicle; the ArduSub SITL path (telemetry.MavlinkTelemetry) is the route to that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TAU = 0.6                     # s, velocity response time constant
MAX_SPEED = 0.25              # scene units / s at full command (scaled by scene size at load)
MAX_YAW = math.radians(30)    # rad / s
BETA = np.array([0.08, 0.05, 0.30])     # per scene-scale unit, BGR order: red attenuates fastest
BACKLIGHT = np.array([90, 75, 30], float)   # BGR veiling light (green-blue water)


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class State:
    pos: np.ndarray          # world position of the camera centre
    yaw: float               # rotation about the scene's vertical axis, relative to the start pose
    vel: np.ndarray          # body-frame velocity: surge, sway, heave
    yaw_rate: float
    t: float = 0.0
    battery: float = 100.0


class VirtualROV:
    def __init__(self, recon_dir: Path, width: int = 640):
        import json
        import pycolmap
        self.dir = Path(recon_dir)
        r = json.loads((self.dir / "recon.json").read_text())
        rec = pycolmap.Reconstruction(str(self.dir / "sparse" / str(r["models"][0]["id"])))
        pts = list(rec.points3D.values())
        self.P = np.array([p.xyz for p in pts], float)
        self.C = np.array([p.color for p in pts], float)[:, ::-1]              # RGB -> BGR
        lo, hi = np.percentile(self.P, 1, 0), np.percentile(self.P, 99, 0)
        keep = np.all((self.P >= lo) & (self.P <= hi), 1)
        self.P, self.C = self.P[keep], self.C[keep]
        ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda x: x.name)
        self.kf = [(im.name, np.array(im.projection_center())) for im in ims]
        first = ims[len(ims) // 2]          # start in the middle of the recorded pass: the best-covered view
        pose = first.cam_from_world() if callable(first.cam_from_world) else first.cam_from_world
        self.R0 = np.array(pose.rotation.matrix())                              # world -> camera (start)
        cam = rec.cameras[first.camera_id]
        k = cam.calibration_matrix()
        self.W0, self.H0 = cam.width, cam.height
        s = width / self.W0
        self.K = np.array(k) * np.array([[s, 1, s], [1, s, s], [1, 1, 1]])
        self.W, self.H = width, int(round(self.H0 * s))
        cams = np.array([c for _, c in self.kf])
        self.scale = float(np.median(np.linalg.norm(self.P[::max(1, len(self.P) // 2000)] - cams.mean(0), axis=1)))
        # world "up" = the camera's -y axis at the start (images are taken roughly level)
        self.up = -self.R0[1]
        c0 = np.array(first.projection_center())
        self.start = c0.copy()
        self.state = State(c0.copy(), 0.0, np.zeros(3), 0.0)
        self.max_speed = MAX_SPEED * self.scale

    # ---- dynamics -----------------------------------------------------------------------------------
    def _R(self) -> np.ndarray:
        """world -> camera rotation for the current yaw (yaw about the world 'up' axis)."""
        u = self.up / np.linalg.norm(self.up)
        a = self.state.yaw
        Kx = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        Ry = np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx            # Rodrigues
        return self.R0 @ Ry.T

    def step(self, cmd: dict, dt: float = 0.1) -> State:
        s = self.state
        target = np.array([cmd.get("surge", 0), cmd.get("sway", 0), cmd.get("heave", 0)], float).clip(-1, 1) * self.max_speed
        a = 1 - math.exp(-dt / TAU)
        s.vel = s.vel + a * (target - s.vel)
        s.yaw_rate = s.yaw_rate + a * (float(np.clip(cmd.get("yaw", 0), -1, 1)) * MAX_YAW - s.yaw_rate)
        s.yaw += s.yaw_rate * dt
        R = self._R()
        fwd, right, down = R[2], R[0], R[1]           # camera axes in world coordinates
        s.pos = s.pos + dt * (s.vel[0] * fwd + s.vel[1] * right + s.vel[2] * down)
        s.t += dt
        s.battery = max(0.0, s.battery - dt * (0.004 + 0.02 * float(np.abs(s.vel).sum() / max(self.max_speed, 1e-9))))
        return s

    # ---- sensors ------------------------------------------------------------------------------------
    def telemetry(self) -> dict:
        s = self.state
        depth = float(np.dot(self.start - s.pos, self.up))          # positive below the start position
        return {"t": round(s.t, 2), "depth_scene_units": round(depth / self.scale, 3), "heading_deg": round(math.degrees(s.yaw) % 360, 1),
                "pitch_deg": 0.0, "roll_deg": 0.0, "speed": round(float(np.linalg.norm(s.vel)) / self.scale, 3),
                "battery_pct": round(s.battery, 1), "source": "simulator"}

    def render(self, water: bool = True) -> np.ndarray:
        R = self._R()
        Xc = (self.P - self.state.pos) @ R.T
        z = Xc[:, 2]
        ok = z > 0.02 * self.scale
        Xc, z, C = Xc[ok], z[ok], self.C[ok]
        uv = (Xc @ self.K.T)
        u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        inside = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        u, v, z, C = u[inside].astype(int), v[inside].astype(int), z[inside], C[inside]
        img = np.zeros((self.H, self.W, 3), float)
        zbuf = np.full((self.H, self.W), np.inf)
        order = np.argsort(-z)                       # far to near: near points overwrite
        rad = np.clip((self.K[0, 0] * 0.006 * self.scale / z).astype(int), 1, 5)
        for i in order:
            r = rad[i]
            y0, y1, x0, x1 = max(0, v[i] - r), min(self.H, v[i] + r + 1), max(0, u[i] - r), min(self.W, u[i] + r + 1)
            img[y0:y1, x0:x1] = C[i]
            zbuf[y0:y1, x0:x1] = np.minimum(zbuf[y0:y1, x0:x1], z[i])
        empty = ~np.isfinite(zbuf)
        d = np.where(empty, 3 * self.scale, zbuf) / self.scale
        if water:
            T = np.exp(-BETA[None, None, :] * d[..., None] * 3)
            img = np.where(empty[..., None], BACKLIGHT, img * T + BACKLIGHT * (1 - T))
        else:
            img[empty] = 0
        return np.clip(img, 0, 255).astype(np.uint8)

    def nearest_keyframe(self) -> tuple[str, float]:
        d = [(float(np.linalg.norm(c - self.state.pos)), n) for n, c in self.kf]
        dist, name = min(d)
        return name, dist / self.scale

    def minimap(self, size: int = 260) -> np.ndarray:
        """Top view (plane orthogonal to 'up'): structure points, recorded path, vehicle and heading."""
        u = self.up / np.linalg.norm(self.up)
        a = np.cross(u, [1, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(u, a)
        cams = np.array([c for _, c in self.kf])
        Q = np.r_[np.c_[self.P @ a, self.P @ b], np.c_[cams @ a, cams @ b]]
        lo, hi = np.percentile(Q, 2, 0), np.percentile(Q, 98, 0)
        lo, hi = np.minimum(lo, np.c_[cams @ a, cams @ b].min(0)), np.maximum(hi, np.c_[cams @ a, cams @ b].max(0))
        sc = (size - 20) / max(float((hi - lo).max()), 1e-9)
        f = lambda X: ((np.c_[X @ a, X @ b] - lo) * sc + 10).astype(int)  # noqa: E731
        m = np.full((size, size, 3), 25, np.uint8)
        for x, y in f(self.P[::max(1, len(self.P) // 4000)]):
            if 0 <= x < size and 0 <= y < size:
                m[y, x] = (120, 120, 120)
        pts = f(cams)
        cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, (216, 180, 0), 1)
        p = f(self.state.pos[None])[0]
        h = f((self.state.pos + self._R()[2] * 0.15 * self.scale)[None])[0]
        cv2.circle(m, tuple(int(x) for x in p), 5, (60, 60, 235), -1)
        cv2.line(m, tuple(int(x) for x in p), tuple(int(x) for x in h), (60, 60, 235), 2)
        return m
