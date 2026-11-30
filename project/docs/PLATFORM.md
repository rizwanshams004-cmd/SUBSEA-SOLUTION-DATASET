# Inspection platform layer (database, assessment, risk, recommendations, PDF report)

This is the part of the proposal that turns detections into what an inspection client uses: a record of the
inspection, findings located on components, a severity and a priority, a recommended action with its basis,
and a PDF report. Everything here runs on the CPU (`src/uwinspect/platform/`), so it can be developed and used
while the GPU trains.

```
images ──► instance masks ──► assessment.py ──► db.py (SQLite) ──► report_pdf.py ──► PDF
           (YOLO model or     component, severity,   inspections, evidence     maintenance plan, worklist,
            expert labels)    condition state, risk  SHA-256, findings,        evidence, rules, limitations,
                              recommendations.py     recommendations, reports  evidence manifest
```

## Commands

```powershell
# a model-based inspection of the grouped LIACi validation images, with the PDF report
uwinspect inspect --liaci val --asset "LIACi ship hulls" --date 2026-11-30 --model D:\FYP\runs\phase0\G1_baseline\weights\best.pt --report --eval-json D:\FYP\runs\phase0\G1_baseline\eval_val.json
# a reference inspection from the expert annotations (checks the rules without detector errors)
uwinspect inspect --liaci val --asset "LIACi ship hulls" --date 2026-11-30 --model expert --report
# any folder of images
uwinspect inspect --images D:\some\frames --asset "Tank test object" --date 2026-12-05 --model <best.pt> --report
# report again from the database; agreement of model-based and expert-based assessment
uwinspect report --inspection 1
uwinspect assess-validate --model <best.pt> --split val --out D:\FYP\workspace\assess_val.json
python -m uwinspect.platform.sensitivity --inspection 1
```
Database: `D:\FYP\workspace\inspections.sqlite`; evidence images and reports: `D:\FYP\workspace\inspections\<id>\`.
The dashboard page **Inspection records & reports** reads the database (read-only) and offers the PDF and the
worklist CSV for download.

## Rules (all transparent project rules for decision support)

| Step | Rule |
|---|---|
| Component | the component mask (valve, sea chest grating, propeller, anode, bilge keel, hull) overlapping the finding most, after dilating the finding by 7 px; a specific component wins over the hull plating it sits on |
| Severity on a component | share of that component affected: Light < 5 %, Moderate ≤ 25 %, Heavy above |
| Severity on hull plating | share of the inspected surface: Light < 1 %, Moderate ≤ 5 %, Heavy above |
| Risk score | defect consequence (defect 3, corrosion 3, paint peel 2, marine growth 1) × component criticality (valve 3, sea chest 3, propeller 3, hull 2, bilge keel 2, anode 1) × severity (1/2/3); marine growth on a sea chest grating counts as criticality 3 (blocked intake) |
| Priority | P1 ≥ 18, P2 ≥ 8, else P3; confidence < 0.5 → flagged "confirm on the video" |
| Condition state per component | CS1 no finding · CS2 only light · CS3 any moderate · CS4 any heavy or any structural "defect" (by analogy with AASHTO/BIRM condition states) |
| Recommendation | first matching row of a 16-rule table (`recommendations.py`); each row names its basis: ISO 4628-3, ISO 12944, IMO 2023 biofouling guidelines, DNV-RP-B401, class survey practice. The thresholds and time frames are project rules, not values from those documents |

What is *not* claimed: no structural-integrity or fitness-for-service assessment. Areas are image pixels, not
calibrated m². Every report and every recommendation carries "decision support only, engineer review
required".

## Evidence so far

**Reference inspection #1** (expert annotations, 239 grouped-validation images): 951 findings, of which
28 are P1, 215 P2 and 708 P3. The 22-page PDF was generated in 9.3 s.

**Sensitivity of the priority rule** (same 951 findings; `inspections/1/sensitivity.json`):

| severity bands × | priority bands × | findings whose priority changes | P1 / P2 / P3 |
|---|---|---|---|
| 1.0 | 1.0 | (reference) | 28 / 215 / 708 |
| 0.8 | 1.0 | 3.8 % | 34 / 239 / 678 |
| 1.2 | 1.0 | 2.7 % | 24 / 197 / 730 |
| 1.0 | 0.8 | 0 % | 28 / 215 / 708 |
| 1.0 | 1.2 | 14.7 % | 7 / 117 / 827 |

Reading: the severity bands matter little. The priority bands are stable when lowered, because risk scores
are products of small integers (…, 8, 9, 12, 18, 27). Raising them moves the 18-point findings from P1 to P2
(for example, a moderate corrosion on a valve). That is a deliberate judgement and should be confirmed with
the supervisor.

**Model vs expert agreement** (`uwinspect assess-validate`): added once the leakage-safe G1 detector is
trained; see `MASTER_TRACKER.md`.

Tests: `tests/test_platform.py` (component assignment, severity, overrides, rule coverage, kappa, database
round trip with history comparison and cascade delete, PDF generation).

## Acquisition and virtual ROV mode (`src/uwinspect/acquisition/`)

One `VideoSource` interface for every camera: `FileSource` (a recorded video, optionally paced in real time:
the **virtual ROV camera**), `WebcamSource`, and `StreamSource` (RTSP/UDP, the Raspberry Pi camera on the
tether). Telemetry is either `SimulatedTelemetry` (a seeded test dive, every sample labelled
`source=simulated`) or `MavlinkTelemetry` (ArduSub or its SITL simulator via pymavlink). The recorder writes
segments with per-frame timestamps, telemetry and gap statistics, and can hand them to Stage A.

```powershell
uwinspect acquire --source D:\FYP\data\external\biofouling_mannix\raw\vessel1\2.mkv --virtual --start 60 --seconds 60 --out D:\FYP\workspace\acquired\demo --ingest
uwinspect acquire --source rtsp://192.168.2.2:8554/cam --mavlink udpin:0.0.0.0:14550 --seconds 600 --out D:\FYP\workspace\acquired\dive1
```
Dashboard **Live view (virtual ROV)**: replays real ROV hull footage (Mannix et al., CC BY 4.0) with the
simulated telemetry overlay, saves snapshots as evidence, and analyses a frame on the CPU through the same
assessment rules. The detector was not trained on that footage, so its detections there are unvalidated.
Tested on a synthetic video (`tests/test_acquisition.py`). The MAVLink path is written against the pymavlink
message set but has **not** been run against ArduSub SITL yet.

## 3D reconstruction (`src/uwinspect/recon/sfm.py`)

Keyframes (the sharpest frame in each 0.5 s window, 960 px) → COLMAP SIFT features, sequential matching,
incremental mapping (pycolmap 4.2.1, CPU). First real result (vessel1/2.mkv, 30 s from 60 s): 60/60 keyframes
registered in one model, 7,395 points, 0.58 px mean reprojection error, 2.7 min on the CPU. The dashboard page
**3D reconstruction** shows the point cloud and the camera path. `scripts/run_recon_study.py` compares
original vs conservative vs fusion keyframes on five segments (paired, same keyframe times). No ground
truth exists for this footage, so quality is internal consistency only: no metric scale, refraction not
modelled.

### Does enhancement help reconstruction? (`scripts/run_recon_study.py`, `workspace/recon/recon_study.json`)

Five 30-s segments of real ROV hull footage; the same keyframe times for every version.

| segment | original: registered / points / models | conservative | conservative fusion |
|---|---|---|---|
| vessel1/2 @60 s | 60/60 · 7,368 · 1 | 60/60 · 10,840 · 1 | 60/60 · 9,812 · 1 |
| vessel1/3 @60 s | 60/60 · 47,056 · 1 | 60/60 · 47,522 · 2 | 60/60 · 48,028 · 2 |
| vessel1/5 @120 s | 0/19 (failed) | 0/19 | 0/19 |
| vessel2/2 @60 s | 31/35 · 925 · 2 | **35/35 · 4,306 · 1** | 35/35 · 3,034 · 1 |
| vessel2/3 @120 s | 0/22 (failed) | 5/22 · 327 · 1 | 2/22 · 38 · 1 |

Reading: the classical enhancement never hurt registration. On the two difficult segments it registered more
keyframes into fewer models (vessel2/2: 31 → 35 keyframes, 2 models → 1, 4.7× the points), and on vessel2/3
original failed while conservative registered 5 keyframes. Mean reprojection error stays at 0.5–0.65 px
throughout. Two segments with few sharp keyframes (19 and 22) fail or almost fail with every version. Five
segments are indicative, not a significance test. The deep branches (UVE-Net) need the GPU and are to be added
when it is free.

## One integrated inspection (`uwinspect inspect-video`, `platform/pipeline.py`)

```powershell
uwinspect models                     # which validated model fills each role, with its validation score
uwinspect inspect-video --video D:\FYP\data\external\biofouling_mannix\raw\vessel2\2.mkv --asset "Vessel 2 hull" --date 2026-11-30 --start 60 --seconds 30
```
Evidence copy (Stage A) → keyframes → **every validated model in the registry** (`platform/models.py`:
defect/component masks, cracks, anodes, fouling severity, paint quality, leak; a role is skipped until its
model is validated, and selection among candidates uses validation scores only) → component-aware
assessment → database (now also frame observations, models used, 3D defects) → 3D reconstruction from
conservatively enhanced keyframes → defect localisation → PDF. Detection runs on the original keyframes, and
reconstruction on enhanced ones, as the enhancement studies indicate (`RESULTS_ENHANCEMENT_RELATIONSHIP.md`).

First runs on real ROV footage that the detector never saw in training (Mannix et al. vessels):
* inspection #3, vessel2/2 (30 s): 35 keyframes, 35/35 in 3D (4,052 points, 0.68 px), 240 s on the CPU.
  G1 found hull and propeller components but **no defects**. That is an honest domain-shift result: the
  footage shows a fouled hull from different vessels and cameras than LIACi; the fouling-severity model (G10)
  is meant for it.
* inspection #4, vessel1/2 (30 s): 60 marine-growth findings, localised on the 3D model.

## Digital twin viewer (dashboard page "Digital twin")

The 3D model of an integrated inspection with one pin per physical defect (coloured by type, sized by the
number of keyframes it was seen in). Selecting a pin shows the evidence keyframes and the recommended action.

## Virtual ROV simulator (`acquisition/simulator.py`, dashboard page "Virtual ROV simulator")

A controllable vehicle (surge / sway / heave / yaw, first-order response with drag) flies inside a reconstructed
scene. The camera view is rendered from the 3D model (z-buffered splats, about 0.07 s per frame) with an
illustrative underwater light model (red attenuates fastest; not calibrated). Next to it is the **closest real
keyframe**, so the inspector can fly through the twin and see what the ROV actually filmed there. The panel
also shows a top-view minimap, telemetry from the vehicle state (`source = "simulator"`), a downloadable pass
log, and CPU analysis of the closest keyframe. This tests the surface-station controls; it is not a
hydrodynamic model of the physical ROV (ArduSub SITL via `MavlinkTelemetry` is the route to that). Tested on a
synthetic COLMAP scene (`tests/test_simulator.py`).
