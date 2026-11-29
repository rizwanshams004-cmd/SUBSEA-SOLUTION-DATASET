# Master progress tracker (proposal = master roadmap)

One line per commitment in the approved proposal. Update this file whenever a status changes. Statuses are
checked against code, tests and result files on disk, never estimated. Status words:
**Done** (implemented, tested, evaluated on real data) · **Partial** · **Not started** ·
**Limitation** (cannot be validated with available data; reported as such).
Last update: 30 Nov 2026, 01:40. Detail: `PROPOSAL_AUDIT_AND_ROADMAP.md` (phases), `DATASET_SURVEY.md` (data, GPU plan).

| # | Proposal commitment | Status | Evidence / latest result | Next step |
|---|---|---|---|---|
| 1 | Video acquisition from ROV | Partial | `acquisition/`: file / webcam / RTSP-UDP sources, segment recorder with timestamps + gap stats, hand-off to Stage A; tested on synthetic video | test with a real camera stream (Raspberry Pi) |
| 1b | Virtual ROV mode | Partial | real ROV hull footage replayed live with SIMULATED telemetry (dashboard Live view, `uwinspect acquire --virtual`); MAVLink telemetry class written | run against ArduSub SITL |
| 2 | Image enhancement | Done | 6 branches + safety checks; LSUI 400 and **UIEB 400 finished** (UVE-Net best PSNR on both: 20.42 / 19.55 dB) | — |
| 2b | Selective enhancement | Partial | rule under-performs (LSUI 18.26 vs UVE-Net 20.42 dB; UIEB 18.08 vs 19.55). Rule study written (`enhance/rule_study.py`: 7 candidate rules incl. a learned selector, pre-registered choice on validation, one test) | runs automatically after the LSUI validation benchmark (queued behind G1) |
| 2c | Scientific evaluation of enhancement | Done | LSUI + UIEB with bootstrap CIs and Wilcoxon tests; RAFT temporal test on 5 real videos | — |
| 3a | Corrosion detection | Partial | LIACi corrosion AP 0.07 (official split, which leaks) | G1 re-baseline on grouped split, then G2, G3 (in-air transfer) |
| 3b | Crack detection | Partial (data ready) | real underwater crack data found, cleaned and split (Zenodo 539, Teng 1 030) | G4 crack segmentation |
| 3c | Coating degradation | Partial | LIACi paint peel AP 0.23 (official split). New: paint-quality grade 1-3 on real hulls (Mannix set) | G1/G2; coating-condition classifier |
| 3d | Pipeline leakage | Partial (data ready) | tank leak data, 699 frames / 11 videos, split by video | G5 leave-one-video-out classifier |
| 3e | Biofouling | Partial | LIACi marine growth AP 0.16 (official split). **New: real underwater fouling-severity set** (Mannix/Bloomfield, ~10k images, SLoF 0-2) downloading | G1/G2; fouling-severity classifier |
| 3f | Structural damage / deformation | Partial / Limitation | LIACi generic `defect` (65 images); second search confirmed no public deformation/dent data | report as limitation |
| 4 | Severity (low / medium / high) | Partial | component-aware Light/Moderate/Heavy (`platform/assessment.py`, tested); sensitivity: ±20 % severity bands change 3-4 % of priorities. Expert-guideline severity data (VT Fair/Poor/Severe) prepared | model-vs-expert agreement on grouped val after G1; G6 severity model |
| 5 | Condition assessment | Partial | visual condition state CS1-CS4 per component (project rule after AASHTO/BIRM), in DB and report | agreement with expert-mask condition states (after G1) |
| 6 | Risk prioritisation | Partial | component-aware: consequence × criticality × severity → P1-P3, with overrides and low-confidence flag; sensitivity table in `PLATFORM.md` | supervisor review of weights |
| 7 | Maintenance recommendations | Partial | 16-rule table, each with basis (ISO 4628-3, ISO 12944, IMO 2023, DNV-RP-B401, class survey) and "engineer review" flag; every defect/severity covered (test) | supervisor review |
| 8 | 3D reconstruction | Partial | COLMAP SfM on real ROV footage (pycolmap, CPU): 60/60 keyframes, 7,395 pts, 0.58 px; dashboard 3D viewer; enhancement-vs-reconstruction study running | defect localisation on the model (item 9) |
| 9 | Digital twin, defect localisation | Not started | — | Phase 4 |
| 10 | Historical inspection records (DB) | Partial | SQLite `inspections.sqlite`: asset, inspection, media (SHA-256), finding, condition, recommendation, report; comparison of two inspections; round-trip + cascade tests; dashboard page | real second inspection of the same asset (only possible with own recordings / ANODE buoy dates) |
| 11 | Predictive analysis | Limitation | no repeated-inspection dataset exists (survey §5) | change detection demo on labelled fixtures only |
| 12 | Automated inspection report (PDF) | Partial | **client PDF** (`uwinspect report`): basis, detector reliability, summary, maintenance plan, worklist, evidence, rules, limitations, SHA-256 manifest. Reference inspection #1: 22 pages in 9.3 s | model-based report after G1 |
| 13 | Surface monitoring dashboard | Partial | Streamlit, 14 pages incl. inspection records & reports, live view (virtual ROV), 3D reconstruction (http://localhost:8501) | manual control panel (needs SITL) |
| 14 | Physical ROV integration | Not started (hardware) | — | Phase 6 |
| H1 | AI-assisted ROV vs diver inspection | Not started | reworded into H1a–c (audit §4) | Phase 7 |

## Data and evaluation hygiene (cross-cutting)

| Item | Status |
|---|---|
| LIACi leakage-safe split | **Done**: `configs/splits/liaci_grouped_seed7.json` (97 % → 8 % of test frames with a train frame within ±2) |
| External datasets: verified, de-duplicated, grouped splits | **Done** for 7 sets (`D:\FYP\data\prepared`), 0 cross-split near-duplicates |
| Multiple seeds / cross-validation | Planned (G7: 3 seeds × grouped 5-fold) |
| GPU tests skip cleanly without CUDA | **Done** (68 pass with GPU, 3 skip without) |
| Roboflow datasets | Blocked: needs your free Roboflow API key |
| ANODE (real-sea anodes, 18k images) | downloading (CC BY-SA) |
| Earlier LIACi detection scores | kept, marked **potentially optimistic** in report, audit, README and dashboard |
