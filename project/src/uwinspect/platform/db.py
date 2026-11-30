"""Inspection database (SQLite): assets, inspections, evidence, findings, condition, recommendations, reports.

SQLite instead of the proposal's MySQL: same SQL, a single file, no server to administer; the schema moves
to MySQL unchanged if a multi-user deployment is needed. Default file: WORKSPACE/inspections.sqlite (on D:).

Every inspection records which model produced its findings and on which split the model was evaluated,
including the flag `potentially_optimistic` for models whose scores come from the leaky official LIACi split.
Evidence files are stored by path + SHA-256, so a report can prove which frame a finding came from.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from ..paths import WORKSPACE
from .assessment import Finding
from .recommendations import recommend

DEFAULT_DB = WORKSPACE / "inspections.sqlite"
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS asset (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT, owner TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS inspection (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES asset(id) ON DELETE CASCADE,
    date TEXT NOT NULL, source TEXT, model_run TEXT, split_scheme TEXT, potentially_optimistic INTEGER DEFAULT 0,
    operator TEXT, notes TEXT, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL, width INTEGER, height INTEGER, t_seconds REAL,
    UNIQUE (inspection_id, path));
CREATE TABLE IF NOT EXISTS finding (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    defect TEXT NOT NULL, component TEXT NOT NULL, confidence REAL, area_px INTEGER, area_pct REAL,
    component_pct REAL, severity TEXT NOT NULL, risk_score INTEGER NOT NULL, priority TEXT NOT NULL,
    verify INTEGER NOT NULL, bbox TEXT, status TEXT DEFAULT 'open');
CREATE TABLE IF NOT EXISTS component_condition (
    inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    component TEXT NOT NULL, condition_state TEXT NOT NULL, findings INTEGER, affected_pct REAL,
    PRIMARY KEY (media_id, component));
CREATE TABLE IF NOT EXISTS recommendation (
    id INTEGER PRIMARY KEY, finding_id INTEGER NOT NULL UNIQUE REFERENCES finding(id) ON DELETE CASCADE,
    action TEXT NOT NULL, timeframe TEXT, basis TEXT, flag TEXT);
CREATE TABLE IF NOT EXISTS report (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    path TEXT NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL, seconds REAL);
CREATE TABLE IF NOT EXISTS frame_observation (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    model TEXT NOT NULL, label TEXT NOT NULL, score REAL, note TEXT);
CREATE TABLE IF NOT EXISTS model_used (
    inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    role TEXT NOT NULL, name TEXT NOT NULL, weights TEXT, validation TEXT, environment TEXT, note TEXT,
    PRIMARY KEY (inspection_id, role));
CREATE TABLE IF NOT EXISTS defect3d (
    id INTEGER PRIMARY KEY, inspection_id INTEGER NOT NULL REFERENCES inspection(id) ON DELETE CASCADE,
    defect TEXT NOT NULL, views INTEGER, points INTEGER, cx REAL, cy REAL, cz REAL, consistency REAL,
    recon_dir TEXT);
CREATE INDEX IF NOT EXISTS finding_priority ON finding (inspection_id, priority, risk_score);
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def connect(path: Path | str = DEFAULT_DB) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(finding)")}
    for col, typ in (("source", "TEXT"), ("cs_estimate", "TEXT")):   # added 30 Nov 2026 (external corrosion models)
        if col not in cols:
            con.execute(f"ALTER TABLE finding ADD COLUMN {col} {typ}")
    con.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    con.commit()
    return con


def asset(con, name: str, kind: str = "ship hull", owner: str | None = None, notes: str | None = None) -> int:
    con.execute("INSERT OR IGNORE INTO asset (name, kind, owner, notes) VALUES (?,?,?,?)", (name, kind, owner, notes))
    return con.execute("SELECT id FROM asset WHERE name=?", (name,)).fetchone()[0]


def inspection(con, asset_id: int, date: str, source: str, model_run: str, split_scheme: str,
               operator: str | None = None, notes: str | None = None) -> int:
    cur = con.execute(
        "INSERT INTO inspection (asset_id, date, source, model_run, split_scheme, potentially_optimistic, "
        "operator, notes, created) VALUES (?,?,?,?,?,?,?,?,?)",
        (asset_id, date, source, model_run, split_scheme, int(split_scheme == "official"), operator, notes,
         time.strftime("%Y-%m-%dT%H:%M:%S")))
    return cur.lastrowid


def media(con, inspection_id: int, path: Path, kind: str = "image", width=None, height=None, t_seconds=None) -> int:
    con.execute("INSERT OR IGNORE INTO media (inspection_id, kind, path, sha256, width, height, t_seconds) "
                "VALUES (?,?,?,?,?,?,?)", (inspection_id, kind, Path(path).as_posix(), sha256(Path(path)),
                                           width, height, t_seconds))
    return con.execute("SELECT id FROM media WHERE inspection_id=? AND path=?",
                       (inspection_id, Path(path).as_posix())).fetchone()[0]


def add_assessment(con, inspection_id: int, media_id: int, result: dict) -> list[int]:
    """Store the output of assessment.assess_image (findings, component condition, recommendations)."""
    ids = []
    for f in result["findings"]:
        f: Finding
        cur = con.execute(
            "INSERT INTO finding (inspection_id, media_id, defect, component, confidence, area_px, area_pct, "
            "component_pct, severity, risk_score, priority, verify, bbox) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (inspection_id, media_id, f.defect, f.component, f.confidence, f.area_px, f.area_pct, f.component_pct,
             f.severity, f.risk_score, f.priority, int(f.verify), ",".join(map(str, f.bbox))))
        rec = recommend(f)
        con.execute("INSERT INTO recommendation (finding_id, action, timeframe, basis, flag) VALUES (?,?,?,?,?)",
                    (cur.lastrowid, rec["action"], rec["timeframe"], rec["basis"], rec["flag"]))
        ids.append(cur.lastrowid)
    for comp, c in result["components"].items():
        con.execute("INSERT OR REPLACE INTO component_condition VALUES (?,?,?,?,?,?)",
                    (inspection_id, media_id, comp, c["condition_state"], c["findings"], c["affected_pct"]))
    return ids


def add_observation(con, inspection_id: int, media_id: int, model: str, label: str, score: float,
                    note: str | None = None) -> None:
    con.execute("INSERT INTO frame_observation (inspection_id, media_id, model, label, score, note) VALUES (?,?,?,?,?,?)",
                (inspection_id, media_id, model, label, score, note))


def add_model(con, inspection_id: int, m) -> None:
    con.execute("INSERT OR REPLACE INTO model_used VALUES (?,?,?,?,?,?,?)",
                (inspection_id, m.role, m.name, str(m.weights), m.headline(), m.environment, m.note))


def observations(con, inspection_id: int) -> list[dict]:
    q = """SELECT o.model, o.label, COUNT(*) AS frames, AVG(o.score) AS mean_score, MAX(o.score) AS max_score
           FROM frame_observation o WHERE o.inspection_id=? GROUP BY o.model, o.label ORDER BY o.model, o.label"""
    return [dict(r) for r in con.execute(q, (inspection_id,))]


def add_report(con, inspection_id: int, path: Path, seconds: float) -> None:
    con.execute("INSERT INTO report (inspection_id, path, sha256, created, seconds) VALUES (?,?,?,?,?)",
                (inspection_id, Path(path).as_posix(), sha256(Path(path)), time.strftime("%Y-%m-%dT%H:%M:%S"), seconds))
    con.commit()


# ---- queries used by the dashboard and the report ------------------------------------------------------
def worklist(con, inspection_id: int) -> list[dict]:
    q = """SELECT f.*, m.path AS media_path, m.sha256 AS media_sha256, r.action, r.timeframe, r.basis, r.flag
           FROM finding f JOIN media m ON m.id = f.media_id LEFT JOIN recommendation r ON r.finding_id = f.id
           WHERE f.inspection_id = ? ORDER BY f.priority, f.risk_score DESC, f.confidence DESC"""
    return [dict(r) for r in con.execute(q, (inspection_id,))]


def summary(con, inspection_id: int) -> dict:
    ins = dict(con.execute("SELECT i.*, a.name AS asset, a.kind AS asset_kind FROM inspection i "
                           "JOIN asset a ON a.id = i.asset_id WHERE i.id=?", (inspection_id,)).fetchone())
    ins["media"] = con.execute("SELECT COUNT(*) FROM media WHERE inspection_id=?", (inspection_id,)).fetchone()[0]
    ins["by_priority"] = {r[0]: r[1] for r in con.execute(
        "SELECT priority, COUNT(*) FROM finding WHERE inspection_id=? GROUP BY priority", (inspection_id,))}
    ins["by_defect"] = {r[0]: r[1] for r in con.execute(
        "SELECT defect, COUNT(*) FROM finding WHERE inspection_id=? GROUP BY defect", (inspection_id,))}
    ins["by_component"] = [dict(r) for r in con.execute(
        """SELECT component, SUM(findings) AS findings, MAX(condition_state) AS worst_state,
                  SUM(condition_state='CS4') AS cs4_images, COUNT(DISTINCT media_id) AS images
           FROM component_condition WHERE inspection_id=? GROUP BY component ORDER BY worst_state DESC""",
        (inspection_id,))]
    return ins


def compare(con, earlier: int, later: int) -> list[dict]:
    """Historical comparison of two inspections of the same asset: findings per (component, defect).
    Counts only - matching individual defects across inspections needs localisation (Phase 4)."""
    a = {(r[0], r[1]): r[2] for r in con.execute(
        "SELECT component, defect, COUNT(*) FROM finding WHERE inspection_id=? GROUP BY 1,2", (earlier,))}
    b = {(r[0], r[1]): r[2] for r in con.execute(
        "SELECT component, defect, COUNT(*) FROM finding WHERE inspection_id=? GROUP BY 1,2", (later,))}
    return [{"component": k[0], "defect": k[1], "earlier": a.get(k, 0), "later": b.get(k, 0),
             "change": b.get(k, 0) - a.get(k, 0)} for k in sorted(set(a) | set(b))]


def export_json(con, inspection_id: int) -> str:
    return json.dumps({"summary": summary(con, inspection_id), "worklist": worklist(con, inspection_id)},
                      indent=1, default=str)
