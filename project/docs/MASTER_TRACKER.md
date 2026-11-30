# Master progress tracker (proposal = master roadmap)

One line per commitment in the approved proposal. Update this file whenever a status changes. Statuses are
checked against code, tests and result files on disk, never estimated. Status words:
**Done** (implemented, tested, evaluated on real data) · **Partial** · **Not started** ·
**Limitation** (cannot be validated with available data; reported as such).
Last update: 30 Nov 2026, 07:05. Leakage-safe results: `RESULTS_GROUPED.md`. Detail: `PROPOSAL_AUDIT_AND_ROADMAP.md` (phases), `DATASET_SURVEY.md` (data, GPU plan).

| # | Proposal commitment | Status | Evidence / latest result | Next step |
|---|---|---|---|---|
| 1 | Video acquisition from ROV | Partial | `acquisition/`: file / webcam / RTSP-UDP sources, segment recorder with timestamps + gap stats, hand-off to Stage A; tested on synthetic video | test with a real camera stream (Raspberry Pi) |
| 1b | Virtual ROV mode | Partial | (a) real ROV footage replayed live with simulated telemetry; (b) **virtual ROV simulator**: controllable vehicle (surge/sway/heave/yaw, drag) inside the reconstructed scene, rendered camera, closest real keyframe, minimap, simulator telemetry, pass log (dashboard page, tested) | ArduSub SITL link |
| 2 | Image enhancement | Done | 6 branches + safety checks; LSUI 400 and **UIEB 400 finished** (UVE-Net best PSNR on both: 20.42 / 19.55 dB) | — |
| 2b | Selective enhancement | **Improved (validated)** | rule study on LSUI validation (7 rules): selective v2 (moderate → UVE-Net-s first) now in production: test LSUI 18.26 → 19.94 dB, UIEB 18.08 → 19.41 dB. Pre-registered overall winner is still always-UVE-Net (20.42 / 19.55): selection is justified by speed, not quality (`RESULTS_SELECTIVE_RULE.md`) | G8: enhancement v2 for detection on grouped split |
| 2c | Scientific evaluation of enhancement | Done | LSUI + UIEB (CIs, Wilcoxon); RAFT temporal; **enhancement × detection × 3D**: enhancement at inference does not help detection (conservative hurts corrosion recall −0.08 [−0.13, −0.03]) but helps 3D registration on difficult footage (`RESULTS_ENHANCEMENT_RELATIONSHIP.md`) | G8 (train on enhanced, grouped split) |
| 3a | Corrosion detection | Partial (validated, weak) | G1 leak-free: grouped val box AP50 0.091, grouped test 0.040. **External trained models studied** (`CORROSION_MODELS.md`): 9 repositories + 2 found; published results reproduced for VT DeepLabV3+ (88.2 % vs 86.67 %), VT YOLO26m-seg, Ostrava UNet++ (exact), uw_nriqa, YOLO26 LIACi (0.1665, exact). Underwater: in-air models do not transfer (precision 0.05-0.11); underwater external models saw our scenes (not evaluable leak-free). YOLO26 second opinion + VT condition states integrated as EXPERIMENTAL options | your decision: fine-tune an external underwater checkpoint on our grouped train split |
| 3b | Crack detection | Partial (data ready) | real underwater crack data found, cleaned and split (Zenodo 539, Teng 1 030) | G4 crack segmentation |
| 3c | Coating degradation | Partial | G1 grouped val: paint peel 0.138 (official 0.23, optimistic). Paint quality 1-3 on real hulls (Mannix) prepared; TWI ISO 4628-3 coated panels downloading; no ISO 4628-2/4/5 data exists | G11 paint-quality classifier (queued) |
| 3d | Pipeline leakage | Partial (data ready) | tank leak data, 699 frames / 11 videos, split by video | G5 leave-one-video-out classifier |
| 3e | Biofouling | Partial | G1 grouped val: marine growth 0.085 (official 0.16, optimistic). Real underwater fouling-severity set prepared (split by vessel) | G2; G10 SLoF classifier (queued) |
| 3f | Structural damage / deformation | Partial / Limitation | G1 grouped val: generic `defect` 0.092; three searches confirm no underwater dent data. In-air car-dent set prepared (289 duplicates removed); G13 dent detector queued, opt-in in the platform | report in-air validation only |
| 4 | Severity (low / medium / high) | Partial | component-aware Light/Moderate/Heavy (`platform/assessment.py`, tested); sensitivity: ±20 % severity bands change 3-4 % of priorities. Expert-guideline severity data (VT Fair/Poor/Severe) prepared | **G1 vs expert masks (grouped val, matched findings): severity 0.88 (κ 0.79)**; G6 severity model (queued) |
| 5 | Condition assessment | Partial | visual condition state CS1-CS4 per component (project rule after AASHTO/BIRM), in DB and report | G1 vs expert: condition state exact 0.60, within one 0.78 (448 image-component pairs) |
| 6 | Risk prioritisation | Partial | component-aware: consequence × criticality × severity → P1-P3, with overrides and low-confidence flag; sensitivity table in `PLATFORM.md` | G1 vs expert: priority 0.93 (κ 0.83), component 0.84 on matched findings; limiting factor is detection recall (corrosion 0.14) · supervisor review of weights |
| 7 | Maintenance recommendations | Partial | 16-rule table, each with basis (ISO 4628-3, ISO 12944, IMO 2023, DNV-RP-B401, class survey) and "engineer review" flag; every defect/severity covered (test) | supervisor review |
| 8 | 3D reconstruction | Partial | COLMAP SfM on real ROV footage (pycolmap, CPU): 60/60 keyframes, 7,395 pts, 0.58 px; dashboard 3D viewer. Enhancement study (5 segments): conservative never hurt and rescued difficult segments (vessel2/2: 31→35 keyframes, 1 model) — indicative | enhancement study result; defect localisation (item 9) |
| 9 | Digital twin, defect localisation | Partial | integrated inspections keep their 3D model + located defects (DB table defect3d); **Digital twin page**: defect pins, evidence frames, actions across frames; inspection #4 (real ROV): 60 findings → 2 physical defects | test on footage with known defect positions |
| 10 | Historical inspection records (DB) | Partial | SQLite `inspections.sqlite`: asset, inspection, media (SHA-256), finding, condition, recommendation, report; comparison of two inspections; round-trip + cascade tests; dashboard page | real second inspection of the same asset (only possible with own recordings / ANODE buoy dates) |
| 11 | Predictive analysis | Limitation | no repeated-inspection dataset exists (survey §5) | change detection demo on labelled fixtures only |
| 12 | Automated inspection report (PDF) | Partial | client PDF with basis, models used + validation, frame observations, maintenance plan, worklist, evidence, **3D model page**, rules, limitations, manifest; integrated reports #3, #4 from real ROV video (4–6 min on CPU) | add G10/G11 grades once trained |
| 13 | Surface monitoring dashboard | Partial | Streamlit, 14 pages incl. inspection records & reports, live view (virtual ROV), 3D reconstruction (http://localhost:8501) | manual control panel (needs SITL) |
| 14 | Physical ROV integration | Not started (hardware) | — | Phase 6 |
| H1 | AI-assisted ROV vs diver inspection | Not started | reworded into H1a–c (audit §4) | Phase 7 |

## Data and evaluation hygiene (cross-cutting)

| Item | Status |
|---|---|
| LIACi leakage-safe split | **Done**: `configs/splits/liaci_grouped_seed7.json` (97 % → 8 % of test frames with a train frame within ±2) |
| External datasets: verified, de-duplicated, grouped splits | **Done** for 7 sets (`D:\FYP\data\prepared`), 0 cross-split near-duplicates |
| G2 screening (RFS, class weights, 1024 px) | **negative**: all three lowered val inspection mAP (−0.011, −0.008, −0.012), mostly via the 11-instance defect class → none kept; rare-class validation is noise-dominated, G7 cross-validation needed |
| Training queue | **paused** 30 Nov 2026 (`D:\FYP\.cache\PAUSE_TRAINING`) for the no-training corrosion study; runs resume from last.pt when the file is deleted |
| Integrated platform | `uwinspect inspect-video`: evidence → keyframes → all validated models (registry) → assessment → DB → 3D → localisation → PDF |
| Leakage-safe detector baseline | **G1 done**: grouped val mask mAP50-95 0.239 (all), 0.088 (inspection classes); official split 0.350 was optimistic |
| Multiple seeds / cross-validation | Planned (G7: 3 seeds × grouped 5-fold) |
| GPU tests skip cleanly without CUDA | **Done** (68 pass with GPU, 3 skip without) |
| Roboflow datasets | Blocked: needs your free Roboflow API key |
| ANODE (real-sea anodes, 18 230 images) | prepared, split by session; same buoy in every session (815k cross-split near-duplicates), so G12 = re-inspection test, optimistic for new assets |
| Earlier LIACi detection scores | kept, marked **potentially optimistic** in report, audit, README and dashboard |
