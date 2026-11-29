"""Telemetry for the surface station: SIMULATED for the virtual ROV, MAVLink for the real one.

SimulatedTelemetry produces a plausible, seeded inspection dive (descent, slow transects along a hull, small
heading and attitude oscillations, a battery draining). Every sample carries source="simulated", and the
dashboard shows it as such: it is a test signal for the interface, not a measurement.

MavlinkTelemetry reads ATTITUDE, VFR_HUD / SCALED_PRESSURE and SYS_STATUS from ArduSub (the firmware used with
the proposal's Matek H743 flight controller) or its software-in-the-loop simulator, through pymavlink, e.g.
"udpin:0.0.0.0:14550". pymavlink is imported only when this class is used.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass


@dataclass
class Sample:
    t: float
    depth_m: float
    heading_deg: float
    pitch_deg: float
    roll_deg: float
    battery_pct: float
    water_temp_c: float | None
    source: str

    def row(self) -> dict:
        return asdict(self)


class SimulatedTelemetry:
    def __init__(self, seed: int = 0, max_depth: float = 6.0, temp_c: float = 14.0):
        r = random.Random(seed)
        self.p = {"ph": r.uniform(0, 6.28), "hd0": r.uniform(0, 360), "max": max_depth, "temp": temp_c,
                  "n": [r.uniform(0, 6.28) for _ in range(4)]}

    def at(self, t: float) -> Sample:
        p = self.p
        t = max(0.0, t)
        descent = min(1.0, t / 40.0)                                    # 40 s to reach working depth
        depth = p["max"] * descent + 0.4 * math.sin(t / 23 + p["ph"]) * descent
        leg = int(t // 90)                                              # 90 s transects, turning 180 deg
        heading = (p["hd0"] + 180 * (leg % 2) + 6 * math.sin(t / 7 + p["n"][0])) % 360
        return Sample(round(t, 3), round(max(0.0, depth), 2), round(heading, 1),
                      round(3 * math.sin(t / 5 + p["n"][1]), 1), round(2 * math.sin(t / 6.5 + p["n"][2]), 1),
                      round(max(0.0, 100 - t / 36), 1), round(p["temp"] - 0.15 * depth, 1), "simulated")


class MavlinkTelemetry:
    def __init__(self, url: str = "udpin:0.0.0.0:14550", timeout: float = 5.0):
        from pymavlink import mavutil      # optional dependency (pip install pymavlink)
        self.m = mavutil.mavlink_connection(url)
        if not self.m.wait_heartbeat(timeout=timeout):
            raise TimeoutError(f"no MAVLink heartbeat on {url}")
        self.t0 = time.monotonic()
        self.last = {"depth_m": math.nan, "heading_deg": math.nan, "pitch_deg": math.nan, "roll_deg": math.nan,
                     "battery_pct": math.nan, "water_temp_c": None}

    def poll(self) -> Sample:
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                break
            k = msg.get_type()
            if k == "ATTITUDE":
                self.last.update(pitch_deg=math.degrees(msg.pitch), roll_deg=math.degrees(msg.roll),
                                 heading_deg=math.degrees(msg.yaw) % 360)
            elif k == "VFR_HUD":
                self.last.update(depth_m=-msg.alt, heading_deg=float(msg.heading))
            elif k == "SYS_STATUS" and msg.battery_remaining >= 0:
                self.last.update(battery_pct=float(msg.battery_remaining))
            elif k == "SCALED_PRESSURE2":
                self.last.update(water_temp_c=msg.temperature / 100.0)
        return Sample(round(time.monotonic() - self.t0, 3), source="mavlink", **self.last)
