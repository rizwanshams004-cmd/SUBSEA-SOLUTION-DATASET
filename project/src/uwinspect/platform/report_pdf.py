"""Automated inspection report: database -> HTML -> PDF (headless Chrome / Edge, no extra dependency).

    uwinspect report --inspection 3            -> <db folder>/inspections/3/report_3.pdf (+ .html)

Contents: inspection basis and evidence integrity, model reliability (validation scores per defect class, so
the reader knows how far to trust each finding type), summary by priority / defect / component condition,
the prioritised worklist with recommendations, annotated evidence images, the rules used, limitations, and
the evidence manifest (SHA-256 per image). Generation time is recorded in the database.
"""
from __future__ import annotations

import html
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from jinja2 import Template

from . import assessment as A
from . import db as DB
from .recommendations import FLAG, RULES

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", "chromium", "google-chrome"]

TEMPLATE = Template(r"""<!doctype html><html><head><meta charset="utf-8"><title>Inspection report {{ s.id }}</title>
<style>
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 9.5pt; color: #13233a; }
h1 { font-size: 20pt; margin: 0 0 2mm; color: #0a1f3c; } h2 { font-size: 13pt; color: #0a1f3c; border-bottom: 2px solid #00b4d8;
padding-bottom: 1mm; margin: 7mm 0 3mm; page-break-after: avoid; } h3 { font-size: 10.5pt; margin: 4mm 0 2mm; }
.band { background: #0a1f3c; color: #e8eef6; padding: 6mm 7mm; border-radius: 2mm; }
.band small { color: #8fb3d9; letter-spacing: .08em; text-transform: uppercase; }
.warn { border-left: 4px solid #e8a33d; background: #fff6e8; padding: 2.5mm 3.5mm; margin: 3mm 0; }
.bad { border-left: 4px solid #d64545; background: #fdeeee; padding: 2.5mm 3.5mm; margin: 3mm 0; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0; } th, td { border-bottom: 1px solid #d5dde8; padding: 1.3mm 1.6mm;
text-align: left; vertical-align: top; } th { background: #eef3f8; font-weight: 600; } tr { page-break-inside: avoid; }
.kpis { display: flex; gap: 3mm; margin: 3mm 0; } .kpi { flex: 1; border: 1px solid #d5dde8; border-radius: 2mm; padding: 3mm; }
.kpi b { font-size: 17pt; display: block; } .P1 { color: #c62828; font-weight: 700; } .P2 { color: #d9822b; font-weight: 700; }
.P3 { color: #6b7a8c; } .ev { display: grid; grid-template-columns: 1fr 1fr; gap: 3mm; } .ev figure { margin: 0; page-break-inside: avoid; }
.ev img { width: 100%; border-radius: 1mm; } figcaption { font-size: 8pt; color: #44556b; } .mono { font-family: Consolas, monospace; font-size: 7.5pt; }
.small { font-size: 8pt; color: #44556b; } .pb { page-break-before: always; }
</style></head><body>
<div class="band"><small>SUBSEA SOLUTION · underwater visual inspection</small>
<h1 style="color:#fff">Inspection report #{{ s.id }}</h1>
<div>Asset: <b>{{ s.asset }}</b> ({{ s.asset_kind }}) · Inspection date: <b>{{ s.date }}</b> · Generated {{ generated }}</div></div>
<div class="bad"><b>Prototype output, decision support only.</b> Findings are detected automatically on images and graded with
transparent project rules. This is a visual condition record, <b>not</b> a structural-integrity or fitness-for-service
assessment. {{ flag }}</div>

<h2>1. Inspection basis</h2>
<table><tr><th style="width:32%">Source</th><td>{{ s.source }}</td></tr>
<tr><th>Images analysed</th><td>{{ s.media }}</td></tr>
<tr><th>Detector</th><td class="mono">{{ s.model_run }}</td></tr>
<tr><th>Evaluation split of the detector</th><td>{{ s.split_scheme }}{% if s.potentially_optimistic %} <b>(official LIACi split: scores potentially optimistic)</b>{% endif %}</td></tr>
<tr><th>Evidence integrity</th><td>SHA-256 recorded for every image (manifest in the appendix)</td></tr></table>
{% if s.model_run == 'expert' %}<div class="warn">Findings in this report come from the <b>expert annotations</b>, not from a model: it is a reference
inspection used to check the assessment rules.</div>{% endif %}

{% if used %}<h3>Models used</h3>
<table><tr><th>role</th><th>model</th><th>validation</th><th>training data</th><th>note</th></tr>
{% for m in used %}<tr><td>{{ m.role }}</td><td>{{ m.name }}</td><td class="small">{{ m.validation }}</td><td class="small">{{ m.environment }}</td>
<td class="small">{{ m.note or '' }}</td></tr>{% endfor %}</table>{% endif %}

{% if rel %}<h3>Detector reliability (validation split, {{ rel.split_scheme }})</h3>
<table><tr><th>Defect class</th><th>mask AP50-95</th><th>mask AP50</th><th>precision</th><th>recall</th><th>reading</th></tr>
{% for c, d in rel.rows %}<tr><td>{{ c }}</td><td>{{ '%.3f'|format(d.mask_ap50_95) }}</td><td>{{ '%.3f'|format(d.mask_ap50) }}</td>
<td>{{ '%.2f'|format(d.precision) }}</td><td>{{ '%.2f'|format(d.recall) }}</td><td>{{ d.reading }}</td></tr>{% endfor %}</table>
<p class="small">Recall = share of real defects found; precision = share of reported findings that are real. Weak classes need manual confirmation.</p>{% endif %}

<h2>2. Summary</h2>
<div class="kpis"><div class="kpi"><span class="P1">P1 urgent</span><b>{{ s.by_priority.get('P1', 0) }}</b></div>
<div class="kpi"><span class="P2">P2 plan</span><b>{{ s.by_priority.get('P2', 0) }}</b></div>
<div class="kpi"><span class="P3">P3 monitor</span><b>{{ s.by_priority.get('P3', 0) }}</b></div>
<div class="kpi">Findings needing confirmation (confidence &lt; {{ lowconf }})<b>{{ nverify }}</b></div></div>
<h3>Findings by defect type</h3><table><tr>{% for k in defects %}<th>{{ k }}</th>{% endfor %}</tr>
<tr>{% for k in defects %}<td>{{ s.by_defect.get(k, 0) }}</td>{% endfor %}</tr></table>
<h3>Visual condition by component</h3>
<p class="small">Condition states (project rule, after AASHTO/BIRM): CS1 no finding · CS2 only light findings · CS3 any moderate finding · CS4 any heavy finding or any structural 'defect'.</p>
<table><tr><th>Component</th><th>images showing it</th><th>findings on it</th><th>worst condition state</th><th>images in CS4</th></tr>
{% for c in s.by_component %}<tr><td>{{ c.component }}</td><td>{{ c.images }}</td><td>{{ c.findings }}</td><td>{{ c.worst_state }}</td><td>{{ c.cs4_images }}</td></tr>{% endfor %}</table>

{% if obs %}<h3>Frame-level observations</h3>
<p class="small">Whole-frame grades from image classifiers (share of keyframes with each label; mean classifier confidence).</p>
<table><tr><th>model</th><th>label</th><th>keyframes</th><th>mean confidence</th></tr>
{% for o in obs %}<tr><td>{{ o.model }}</td><td>{{ o.label }}</td><td>{{ o.frames }}</td><td>{{ '%.2f'|format(o.mean_score) }}</td></tr>{% endfor %}</table>
{% if leak_frames %}<div class="bad"><b>Possible leak</b> flagged on {{ leak_frames }} keyframe(s) by a classifier trained on
<b>tank</b> releases only: confirm on the video before any action.</div>{% endif %}{% endif %}

<h2 class="pb">3. Maintenance plan</h2>
<p class="small">Findings grouped by the recommended action (rule numbers refer to section 6). Highest priority first.</p>
<table><tr><th>rule</th><th>action</th><th>when</th><th>findings</th><th>highest priority</th><th>finding numbers</th></tr>
{% for a in plan %}<tr><td>R{{ a.rule }}</td><td>{{ a.action }}</td><td>{{ a.timeframe }}</td><td>{{ a.n }}</td><td class="{{ a.priority }}">{{ a.priority }}</td>
<td class="small">{{ a.ids }}</td></tr>{% endfor %}</table>

<h2>4. Prioritised worklist</h2>
<p class="small">All P1 and P2 findings{% if cut %} (P3: first {{ cut }} shown; full list in inspection.json){% endif %}. F-numbers match the labels on the evidence images; ⚑ = low confidence, confirm on the video.</p>
<table><tr><th>F</th><th>priority (score)</th><th>defect</th><th>component</th><th>severity</th><th>conf.</th><th>image</th><th>rule</th></tr>
{% for r in rows %}<tr><td>F{{ r.id }}</td><td class="{{ r.priority }}">{{ r.priority }} ({{ r.risk_score }})</td><td>{{ r.defect }}</td>
<td>{{ r.component }}</td><td>{{ r.severity }}{% if r.component_pct and r.component != 'ship_hull' %} <span class="small">({{ '%.0f'|format(r.component_pct) }} % of it)</span>{% endif %}{% if r.cs_estimate %}<br><span class="small">state est.: {{ r.cs_estimate }} (in-air model)</span>{% endif %}{% if r.source and r.source != 'model' %}<br><span class="small">{{ r.source }}</span>{% endif %}</td>
<td>{{ '%.2f'|format(r.confidence) }}{% if r.verify %} ⚑{% endif %}</td><td class="mono">{{ r.image }}</td><td>R{{ r.rule }}</td></tr>{% endfor %}</table>

<h2 class="pb">5. Evidence</h2>
<div class="ev">{% for e in evidence %}<figure><img src="{{ e.src }}"><figcaption><b>{{ e.name }}</b> · {{ e.caption }}</figcaption></figure>{% endfor %}</div>

{% if d3 %}<h2 class="pb">6. 3D model and located defects</h2>
<p>{{ d3.registered }}/{{ d3.keyframes }} keyframes registered · {{ d3.points }} 3D points · reprojection error
{{ '%.2f'|format(d3.reproj) }} px · reconstruction from {{ d3.enhancement }} keyframes.
{{ d3.n2d }} 2D findings → <b>{{ d3.n3d }} physical defects</b> ({{ d3.multi }} seen in several keyframes).</p>
{% if d3.img %}<img src="{{ d3.img }}" style="width:100%;border-radius:1mm">{% endif %}
<p class="small">View along the main axis of the reconstructed surface (relative units, no metric scale). Grey: reconstructed
points; colours: points of located defects. The same physical defect seen in several keyframes is counted once here.</p>
<table><tr><th>defect</th><th>keyframes</th><th>points</th><th>view consistency</th></tr>
{% for d in d3.rows %}<tr><td>{{ d.defect }}</td><td>{{ d.views }}</td><td>{{ d.points }}</td><td>{{ '–' if d.consistency is none else '%.2f'|format(d.consistency) }}</td></tr>{% endfor %}</table>
{% endif %}

<h2 class="pb">{{ '7' if d3 else '6' }}. Rules used</h2>
<table><tr><th>Quantity</th><th>Rule</th></tr>
<tr><td>Component</td><td>component mask overlapping the finding most (finding dilated by {{ A.DILATE }} px); specific components win over hull plating</td></tr>
<tr><td>Severity on a component</td><td>share of the component affected: Light &lt; {{ A.SEV_BANDS_COMPONENT_PCT[0] }} %, Moderate ≤ {{ A.SEV_BANDS_COMPONENT_PCT[1] }} %, Heavy above</td></tr>
<tr><td>Severity on hull plating</td><td>share of the inspected surface: Light &lt; {{ A.SEV_BANDS_PCT[0] }} %, Moderate ≤ {{ A.SEV_BANDS_PCT[1] }} %, Heavy above</td></tr>
<tr><td>Risk score</td><td>defect consequence {{ A.DEFECT_CONSEQUENCE }} × component criticality {{ A.COMPONENT_CRITICALITY }} × severity (1/2/3); override: marine growth on sea chest grating = criticality 3</td></tr>
<tr><td>Priority</td><td>P1 ≥ {{ A.PRIORITY_BANDS[0] }}, P2 ≥ {{ A.PRIORITY_BANDS[1] }}, else P3</td></tr></table>
<h3>Recommendation rules (first match applies)</h3>
<table><tr><th>rule</th><th>defect</th><th>component</th><th>severity</th><th>action</th><th>when</th><th>basis</th></tr>
{% for r in rules %}<tr><td>R{{ loop.index }}</td><td>{{ r.defect }}</td><td>{{ r.component }}</td><td>{{ r.severity }}</td><td>{{ r.action }}</td><td>{{ r.timeframe }}</td><td>{{ r.basis }}</td></tr>{% endfor %}</table>
<p class="small">Bases name the document that defines the concept (ISO 4628-3 rust grades, ISO 12944 coatings, IMO 2023 biofouling guidelines,
DNV-RP-B401 cathodic protection, class survey practice). Thresholds and time frames are project rules, not values taken from those documents.</p>

<h2>{{ '8' if d3 else '7' }}. Limitations</h2><ul>
<li>Areas are measured in image pixels, not calibrated square metres; severity depends on viewing distance and angle.</li>
<li>Only surface appearance is assessed: no wall thickness, crack depth or load information.</li>
<li>Detector accuracy differs strongly by class (section 1); low-confidence findings (⚑) must be confirmed on the video.</li>
<li>The same physical defect may appear in several images and is then listed more than once (no 3D localisation yet).</li>
<li>Rules and thresholds are transparent project choices for decision support and have not been calibrated by a classification society.</li></ul>

<h2 class="pb">Appendix: evidence manifest</h2>
<table class="mono"><tr><th>image</th><th>SHA-256</th></tr>{% for m in manifest %}<tr><td>{{ m.path }}</td><td>{{ m.sha256 }}</td></tr>{% endfor %}</table>
</body></html>""")


def _reading(d: dict) -> str:
    ap = d["mask_ap50"]
    return "reliable" if ap >= 0.6 else ("usable, confirm findings" if ap >= 0.3 else "weak: manual check required")


def reliability(eval_json: Path | None) -> dict | None:
    if not eval_json or not Path(eval_json).is_file():
        return None
    e = json.loads(Path(eval_json).read_text())
    rows = []
    for c in A.DEFECTS:
        d = e.get("per_class_detail", {}).get(c)
        if d:
            rows.append((c, {**d, "reading": _reading(d)}))
    return {"split_scheme": e.get("split_scheme", "official") + f" / {e.get('split', 'val')}", "rows": rows}


def browser() -> str:
    for b in BROWSERS:
        if Path(b).is_file() or shutil.which(b):
            return b
    raise RuntimeError("no Chrome/Edge found for PDF printing")


DEFECT_RGB = {"corrosion": (230, 110, 40), "paint_peel": (240, 200, 60), "marine_growth": (80, 200, 80),
              "defect": (235, 60, 60), "crack": (200, 60, 230)}


def render_3d(recon_dir: Path, out_png: Path) -> bool:
    """Orthographic view of the sparse model along its smallest principal axis, defect points coloured."""
    import pycolmap
    r = json.loads((recon_dir / "recon.json").read_text())
    if not r.get("models"):
        return False
    rec = pycolmap.Reconstruction(str(recon_dir / "sparse" / str(r["models"][0]["id"])))
    ids = list(rec.points3D.keys())
    P = np.array([rec.points3D[i].xyz for i in ids])
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    keep = np.all((P >= lo) & (P <= hi), 1)
    c = P[keep].mean(0)
    _, _, vt = np.linalg.svd(P[keep] - c, full_matrices=False)
    uv = (P - c) @ vt[:2].T
    W, H = 1400, 700
    a, b = np.percentile(uv[keep], 1, 0), np.percentile(uv[keep], 99, 0)
    sc = min((W - 40) / max(b[0] - a[0], 1e-9), (H - 40) / max(b[1] - a[1], 1e-9))
    xy = ((uv - a) * sc + 20).astype(int)
    img = np.full((H, W, 3), 250, np.uint8)
    for (x, y), k in zip(xy, keep):
        if k and 0 <= x < W and 0 <= y < H:
            cv2.circle(img, (int(x), H - int(y)), 1, (170, 170, 170), -1)
    dpath = recon_dir / "defects3d.json"
    if dpath.is_file():
        idx = {i: n for n, i in enumerate(ids)}
        for d in json.loads(dpath.read_text())["defects"]:
            col = DEFECT_RGB.get(d["class"], (0, 0, 0))[::-1]
            for pid in d.get("point_ids", []):
                n = idx.get(pid)
                if n is not None and keep[n]:
                    cv2.circle(img, (int(xy[n][0]), H - int(xy[n][1])), 3, col, -1)
    cams = np.array([im.projection_center() for im in rec.images.values() if im.has_pose])
    if len(cams):
        cxy = (((cams - c) @ vt[:2].T - a) * sc + 20).astype(int)
        for (x, y) in cxy:
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(img, (int(x), H - int(y)), 3, (216, 180, 0), -1)
    cv2.imwrite(str(out_png), img)
    return True


def build(inspection_id: int, db_path: Path = DB.DEFAULT_DB, eval_json: Path | None = None,
          max_p3: int = 40, n_evidence: int = 12) -> Path:
    t0 = time.time()
    con = DB.connect(db_path)
    s = DB.summary(con, inspection_id)
    wl = DB.worklist(con, inspection_id)
    for r in wl:
        r["image"] = Path(r["media_path"]).name
        r["rule"] = next((i + 1 for i, u in enumerate(RULES) if r["action"] and r["action"].endswith(u.action)), "-")
    plan = {}
    for r in wl:
        a = plan.setdefault(r["rule"], {"rule": r["rule"], "action": RULES[r["rule"] - 1].action if r["rule"] != "-"
                                        else r["action"], "timeframe": r["timeframe"], "n": 0, "priority": "P3", "ids": []})
        a["n"] += 1
        a["priority"] = min(a["priority"], r["priority"])
        a["ids"].append(r["id"])
    plan = sorted(plan.values(), key=lambda a: (a["priority"], -a["n"]))
    for a in plan:
        ids = a["ids"]
        a["ids"] = ", ".join(f"F{i}" for i in ids[:25]) + (f" … (+{len(ids) - 25})" if len(ids) > 25 else "")
    p3 = [r for r in wl if r["priority"] == "P3"]
    rows = [r for r in wl if r["priority"] != "P3"] + p3[:max_p3]
    base = Path(db_path).parent / "inspections" / str(inspection_id)
    ev, seen = [], set()
    for r in wl:                       # evidence: images of the highest-priority findings, one image each
        if r["image"] in seen or not (base / "evidence" / r["image"]).is_file():
            continue
        seen.add(r["image"])
        fs = [x for x in wl if x["image"] == r["image"]]
        ev.append({"src": (base / "evidence" / r["image"]).as_uri(), "name": r["image"],
                   "caption": ", ".join(f"F{x['id']} {x['priority']} {x['defect']} on {x['component']}" for x in fs[:4])
                   + (" …" if len(fs) > 4 else "")})
        if len(ev) >= n_evidence:
            break
    manifest = [dict(m) for m in con.execute("SELECT path, sha256 FROM media WHERE inspection_id=? ORDER BY path",
                                             (inspection_id,))]
    for m in manifest:
        m["path"] = Path(m["path"]).name
    used = [dict(r) for r in con.execute("SELECT * FROM model_used WHERE inspection_id=? ORDER BY role", (inspection_id,))]
    obs = DB.observations(con, inspection_id)
    leak_frames = sum(o["frames"] for o in obs if o["label"] == "leak")
    d3 = None
    rdir = base / "recon"
    if (rdir / "recon.json").is_file():
        rj = json.loads((rdir / "recon.json").read_text())
        if rj.get("models"):
            m0 = rj["models"][0]
            loc = json.loads((rdir / "defects3d.json").read_text()) if (rdir / "defects3d.json").is_file() else {}
            png = base / "recon_view.png"
            ok = render_3d(rdir, png)
            d3 = {"registered": m0["registered"], "keyframes": rj["keyframes"], "points": m0["points"],
                  "reproj": m0["mean_reprojection_error_px"], "enhancement": rj.get("enhancement", "original"),
                  "n2d": loc.get("findings_2d", 0), "n3d": loc.get("physical_defects", 0),
                  "multi": loc.get("seen_in_several_views", 0), "img": png.as_uri() if ok else None,
                  "rows": [dict(r) for r in con.execute("SELECT defect, views, points, consistency FROM defect3d "
                                                        "WHERE inspection_id=? ORDER BY views DESC, points DESC LIMIT 25",
                                                        (inspection_id,))]}
    out_html = base / f"report_{inspection_id}.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(TEMPLATE.render(
        s=s, rows=rows, plan=plan, used=used, obs=obs, leak_frames=leak_frames, d3=d3, cut=max_p3 if len(p3) > max_p3 else 0, evidence=ev, manifest=manifest, rules=RULES, A=A,
        defects=A.DEFECTS, flag=html.escape(FLAG), lowconf=A.LOW_CONF, nverify=sum(r["verify"] for r in wl),
        rel=reliability(eval_json), generated=time.strftime("%Y-%m-%d %H:%M")), encoding="utf-8")
    pdf = out_html.with_suffix(".pdf")
    prof = base / ".browser_profile"
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={prof}", f"--print-to-pdf={pdf}", out_html.as_uri()],
                   check=True, timeout=180, capture_output=True)
    shutil.rmtree(prof, ignore_errors=True)
    DB.add_report(con, inspection_id, pdf, time.time() - t0)
    return pdf
