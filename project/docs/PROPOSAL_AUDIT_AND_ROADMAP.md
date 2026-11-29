# Proposal audit and implementation roadmap

Audit of the approved proposal *"Remotely Operated Underwater Vehicle for Vision-Based Infrastructure
Inspection"* (M. Rizwan, CIIT/FA23-BCS-013/ATK; supervisor Mr. Irshadullah) against the repository on branch
`image-processing-pipeline`, 29 Nov 2026.

**How this audit was done.** Every status below was checked against code that exists, tests that run, and
result files on disk (`D:\FYP\workspace`, `D:\FYP\runs`). Numbers are copied from those files, not estimated.
"Complete" means implemented, tested, and evaluated on real data; "Partial" means some of it exists or it
exists without validation; "Missing" means no code.

**What this project is.** A scientifically evaluated *academic prototype* (proposal §6: "prototype-level
implementation and simulation-based or small-scale testing"). Nothing in it is, or may be presented as, an
engineering-grade structural safety or fitness-for-service assessment.

---

## 1. Status at a glance

| # | Capability (proposal section) | Status | Evidence in the repository |
|---|---|---|---|
| 1 | Underwater video acquisition (§4, §7.2.1) | **Partial** | Recorded files only: `stage_a_ingest.py` (read-only copy, SHA-256, per-frame timestamps, VFR/gap detection). No live capture (no webcam/RTSP/camera code). |
| 1b | Virtual ROV mode (Gantt: "Simulation & Virtual Prototyping") | **Missing** | None. The homepage animation is decoration, not a simulator. |
| 2 | Image enhancement (§4, §7.2.2) | **Complete** | 6 branches (`enhance/`): original, conservative, Ancuti fusion, official UVE-Net, UVE-Net-s, UnDIVE; safety checks; tests. |
| 2b | Selective enhancement | **Partial** | Rule implemented (`enhance/selector.py`) and evaluated, **but it under-performs** (see §3.1). |
| 2c | Scientific evaluation | **Complete** (UIEB running) | LSUI 400 pairs with CIs and paired tests; RAFT temporal test on 5 real videos; UIEB benchmark in progress. |
| 3 | Multi-defect detection & classification (§4, §7.2.3) | **Partial** | YOLO11s-seg on LIACi (10 classes incl. corrosion, paint peel = coating degradation, marine growth = biofouling, generic defect). **Cracks and pipeline leakage: not covered.** Corrosion AP is weak (0.07). |
| 4 | Severity assessment (low/medium/high, §7.2.4) | **Partial** | `detection/findings.py`: Light/Moderate/Heavy by area, ISO 4628-3 Ri grade per image. Rule is illustrative; Ri grade agrees with experts on 39 % of rusted test images. |
| 5 | Structural condition assessment ("structural health", §4) | **Missing** (visual proxy only) | Only per-image Ri grade / % surface affected. No asset- or zone-level condition index. Must be framed as a *visual condition rating*, not structural health. |
| 6 | Risk prioritisation (§4) | **Partial** | P1–P3 = class consequence × severity; CSV worklist export in the dashboard. Not component-aware, not validated. |
| 7 | Maintenance recommendations (§4) | **Missing** | None. |
| 8 | 3D reconstruction (§7.2.6) | **Missing** | Only a readiness proxy: SIFT/RANSAC inlier counts per method on real video (`stage_e/temporal.py`). |
| 9 | Digital twin & defect localisation (§4) | **Missing** | None. |
| 10 | Historical inspection records (§8: MySQL/Firebase) | **Missing** (files only) | Each inspection is a self-describing folder with manifests; no database, no cross-inspection queries. |
| 11 | Predictive analysis (§ summary) | **Missing** | No code, and **no repeated-inspection data exists** to support it (see §4.3). |
| 12 | Automated inspection report (§7.2.7, Gantt "PDF report") | **Partial** | Per-video Stage C HTML report and the research report (`EXPERIMENTAL_REPORT.md`). No client inspection report (PDF) with findings, severity, risk, recommendations. |
| 13 | Surface monitoring & control dashboard (§8) | **Partial** | Streamlit dashboard (11 pages, post-processing, live training curves, risk register, CPU detection). No live video, telemetry or control. Project homepage (`website/`). |
| 14 | Physical ROV integration (§8 hardware list) | **Missing** (hardware) | No hardware interface code (no MAVLink, camera driver or tether protocol). |

Also promised and still open: the **H1 hypothesis** (AI-assisted ROV vs diver inspection, §7.1) and the
**2–3 day report turnaround** (§7.2.8). See §4.1.

---

## 2. What is done and verified

### 2.1 Pipeline Stages A–C (offline, recorded video)
- **Stage A, evidence:** read-only copy, SHA-256, ffprobe metadata, per-frame timestamps, VFR and dropped-frame
  detection, processing manifest with acceptance checks (`stage_a_ingest.py`, `provenance.py`, `video_io.py`).
- **Stage B, quality:** focus, exposure, colour cast, haze (UDCP), noise, motion, duplicates → clips, conditions
  and keyframes (`stage_b_quality.py`, `quality/`).
- **Stage C, enhancement:** 6 branches, structure / edge / clipping / flicker checks, clip-level selection with
  human-review fallback, HTML report (`stage_c_enhance.py`, `enhance/`, `report.py`).
- Tests: 59 collected in 8 files (synthetic ground truth plus real-model checks). Audit run with the GPU hidden
  (it was busy with UIEB): **56 passed**; 3 GPU tests (`test_undive_and_slowtv_load_exactly`,
  `test_stage_c_runs_and_records_everything`, `test_selection_follows_hint_and_safety`) error instead of skipping
  when no GPU is present. They passed in the last full GPU run; making them skip cleanly is a Phase 0 item.

### 2.2 Stage E: evaluation on real data (numbers from `workspace/stage_e/`)
**LSUI, 400 test pairs** (no model trained on LSUI):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CIEDE2000 ↓ | new clipping | ms/img |
|---|---|---|---|---|---|---|
| original | 17.68 | 0.763 | 0.372 | 16.97 | 0.000 | 5 |
| conservative | 17.18 | 0.780 | 0.320 | 15.80 | 0.009 | 22 |
| fusion | 18.58 | 0.814 | 0.303 | 14.69 | 0.004 | 47 |
| **UVE-Net** | **20.42** | **0.828** | **0.285** | **11.82** | 0.001 | 142 |
| UVE-Net-s | 19.92 | 0.798 | 0.294 | 12.67 | 0.000 | 20 |
| UnDIVE | 18.57 | 0.768 | 0.297 | 13.81 | **0.187** | 562 |
| selective | 18.26 | 0.792 | 0.309 | 14.77 | 0.001 | 64 |

**Temporal stability, 5 real videos (UVE-38K Part I, 150 frames each, 640 px), RAFT-aligned:** extra flicker over
the original: UVE-Net +0.0024, UVE-Net-s +0.0024, fusion +0.0052, UnDIVE +0.0062, selective +0.0079,
conservative +0.0111 (warp error). UnDIVE was fine-tuned on UVE-38K, so its reference scores there are not fair.

**UIEB (890 pairs):** benchmark running at the time of writing. UnDIVE was trained on UIEB (not leakage-free).

### 2.3 Detection study (LIACi, 191 official test images; `runs/detector/cross_eval.json`)

> **Potentially optimistic (official split).** These scores use the LIACi authors' train/test split, in which 97 % of test frames have a training frame within +-2 frame numbers of the same video. They are kept unchanged for the record, but they partly measure recognition of neighbouring frames. Leakage-safe scores on the scene-grouped split (G1 onward) are in `runs/phase0/G*` and docs/DATASET_SURVEY.md; use those for claims.
Mask mAP50-95 when the same preparation is used for training and testing:
original **0.350**, selective 0.344, conservative 0.334, UVE-Net 0.324. Best model overall: original + selective
mixed training, 0.356 / 0.357. One training run (seed 0) per model.

Per-class AP50-95 (baseline, original images): anode 0.58, sea chest 0.52, ship hull 0.50, bilge keel 0.48,
propeller 0.46, valve 0.40, **paint peel 0.23, marine growth 0.16, defect 0.09, corrosion 0.07**. The inspection
classes, which matter most to the proposal, are the weakest.

### 2.4 Findings, severity, priority (`detection/findings.py`)
916 findings on 191 test images (baseline model); P1/P2/P3 by an illustrative rule; Ri grade per image agrees
exactly with the experts' grade on 86 % of all images but only **39 % of the 23 rusted images** (57 % for the
selective model). Shown honestly on the dashboard's "Findings & risk register" page.

### 2.5 Interfaces
Streamlit dashboard `uwinspect dashboard` → http://localhost:8501 (11 pages, CPU only);
project homepage `website/` → http://localhost:8600.

---

## 3. Scientific findings so far (including negative ones)

1. **Enhancement improves colour fidelity, not detection.** UVE-Net is clearly best on reference metrics and
   temporal stability, yet every "always enhance" detector is below the original-image baseline (0.350). This
   agrees with the literature in `resources/` (papers [8]–[10]).
2. **The selective rule needs revision.** On LSUI it chose "conservative" for 218 of 400 images, the weakest
   branch there (17.18 dB), so selective (18.26 dB) is well below UVE-Net (20.42 dB). It also inherits
   conservative's flicker on video. Cause: the rule's candidate order puts conservative first for "moderate"
   images, and no quality comparison between candidates is made. It must be re-tuned **on a validation split**,
   not on the test sets, to keep the evaluation honest.
3. **No-reference scores are unreliable.** UCIQE vs SSIM: Spearman ρ = −0.44 on LSUI.
4. **Defect detection of inspection classes is weak** (corrosion 0.07, defect 0.09) and needs work before any
   severity or risk output can be trusted.
5. **Statistical strength:** one seed per detector; differences below ~0.01 mAP are not distinguishable from noise.

---

## 4. Claims in the proposal that must be reworded or scoped

| Proposal wording | Problem | Recommended wording for the thesis |
|---|---|---|
| "structural health assessment / evaluation" | Structural health needs wall thickness (UT/NDT), loads and engineering analysis; images show the surface only. | "Visual condition rating" (surface-defect coverage, Ri grade per zone). State explicitly: not a fitness-for-service assessment. |
| "predictive analysis" | Needs repeated inspections of the same asset; none exist in any dataset we have. | "Change detection between inspections, and trend projection when ≥ 3 inspections of the same asset exist." Report it as a capability, tested with labelled synthetic fixtures, with no predictive accuracy claimed. |
| H1: "significant improvement … compared to traditional diver-based inspection" | Cannot be measured without diver data. | Measurable sub-hypotheses: H1a detection accuracy vs expert labels; H1b review time per hour of video, pipeline vs manual review (small user study); H1c enhancement effect on detection (already tested). |
| "real-time defect detection" (vision statement) | The proposal's own method is lab processing (§7.2.5). | "Near-real-time preview at the surface station; full analysis offline." Report measured throughput. |
| "cracks, pipeline leakage" | No underwater training data in the repository. | Keep as targets; if suitable licensed data cannot be found, report as a documented limitation (see Phase 2). |
| "accurate … reliable" | Unqualified. | Always quote the measured metric, the dataset and the confidence interval. |

---

## 5. Roadmap

Ordered so that everything that can be built **and validated without hardware** comes first. Effort is in
working weeks for one developer; the proposal's Gantt chart puts "Deployment & Validation" in Dec–Jan, so Phases
0–3 are the core, 4–5 are strong additions, and 6 depends on the hardware build.
Priority: **M** = must (promised and feasible), **S** = should, **C** = could.

### Phase 0: Consolidate the science (1 week) · M
| Task | Validation / acceptance |
|---|---|
| Finish UIEB benchmark; add to report | Same table format as LSUI; leakage noted for UnDIVE |
| GPU tests skip cleanly when no GPU is present; full suite green on GPU and CPU | `pytest` passes in both settings |
| Revise the selective rule: compare candidates by a quality/safety score instead of a fixed order; give flicker more weight | Tuned on a **held-out LSUI validation split** (new, disjoint from the 400 test images); then reported once on the untouched test sets. Target: selective ≥ best single branch on PSNR/ΔE with ≤ its flicker |
| 3 seeds for R1, R2-selective, R3-selective (≈ 9 GPU-hours each run set) | Mean ± std; claim a difference only when it exceeds the seed variation |
| Raise inspection-class accuracy: larger input (1024 px), longer training, class-balanced sampling, YOLO11m-seg if memory allows | Per-class AP on the LIACi test set; corrosion AP is the headline number |

### Phase 1: Inspection outputs a client can use (2 weeks) · M
| Task | Method | Validation |
|---|---|---|
| **Inspection database** (history) | SQLite (same SQL as the proposal's MySQL; file-based, zero admin) with tables: asset, inspection, video, clip, frame, finding, recommendation, report. Import from the existing inspection folders and findings CSVs | Round-trip test: import → query → re-export equals source; referential integrity tests |
| **Component-aware findings** | Overlap each defect mask with LIACi component masks (anode, propeller, sea chest, valve, hull…) → "corrosion on anode" | Agreement with expert masks on the test set (precision/recall of the component assignment) |
| **Severity validation** | Compare model severity with severity computed from expert masks for matched instances | Confusion matrix and Cohen's κ; report honestly |
| **Visual condition rating** per image / clip / asset zone | Aggregate % surface affected and Ri grade per component and per clip | Agreement with the same rating computed from expert masks |
| **Risk prioritisation v2** | Consequence by component (e.g. defect on a valve > on hull plating) × severity × confidence | Unit tests of the rule; sensitivity table; stated as decision support |
| **Maintenance recommendations** | Transparent rule table mapping (defect, component, severity, Ri) → action, e.g. "Ri4–Ri5 on hull plating → coating repair within next maintenance window; heavy corrosion → close visual inspection and ultrasonic thickness measurement" | Every rule cites its source (ISO 4628-3, ISO 12944 or the supervisor); output always marked "for engineer review" |
| **Automated inspection report (PDF)** | HTML template → PDF with headless Chrome: summary, evidence hash, coverage, findings table, images with masks, severity, risk, recommendations, limitations | Generated for real inspections; checked that every number matches the database; timing per report recorded (supports the 2–3 day claim) |

### Phase 2: Defect coverage (2 weeks, overlaps Phase 1) · M/S
| Task | Plan | Validation |
|---|---|---|
| Cracks | The only crack labels we hold are in-air (`corrosion_bi3q3`, CC BY 4.0). Option A: search for a licensed underwater crack set. Option B: train on in-air cracks and test transfer on underwater images, reported as a domain-gap experiment | AP on a held-out set; transfer gap reported |
| Pipeline leakage | No data held. Search for a public, licensed underwater leak / bubble-plume dataset; if none, a small controlled tank recording (needs only a camera and an air line) | If neither is possible: documented limitation, not a fabricated result |
| Coating degradation, biofouling, general anomaly | Already covered by LIACi (paint peel, marine growth, defect) | Per-class AP (Phase 0) |

### Phase 3: Acquisition, virtual ROV and live surface station (2–3 weeks) · M
| Task | Plan | Validation |
|---|---|---|
| **Acquisition module** | One `VideoSource` interface with implementations for file, webcam and RTSP/UDP stream; records segments with timestamps and hashes into Stage A | Timestamp accuracy vs source; zero dropped frames at 1080p30 on this PC; hash matches |
| **Virtual ROV mode** | Replays real underwater video (UVE-38K, LIACi sequences) as a live stream with simulated telemetry (depth, heading, time); optional 3D camera fly-through of the Phase 4 model | Latency and throughput measured; identical results to offline processing of the same video |
| **ArduSub SITL link** | MAVLink (`pymavlink`) against the ArduSub software-in-the-loop simulator, the firmware family used with the proposal's Matek H743 controller | Command round-trip latency; arming, depth-hold and heading commands verified in SITL |
| **Surface dashboard: live view** | Live video panel, enhancement preview with UVE-Net-s (20 ms/img measured), detection overlay, telemetry, record/mark-finding buttons, manual control panel (sends to virtual ROV / SITL) | Frame rate and end-to-end latency on the GTX 1660 SUPER; usability walkthrough |

### Phase 4: 3D reconstruction, digital twin, defect localisation (3 weeks) · S
| Task | Plan | Validation |
|---|---|---|
| 3D reconstruction | COLMAP or Meshroom (proposal §8) on keyframes from real underwater video | Registered-image ratio, reprojection error, point count. **Research question:** does enhancement improve reconstruction? Compare raw vs each enhancement branch (extends the SIFT-inlier result) |
| Scale | Without a known reference the model has no metric scale; report relative geometry only, or use a reference object of known size in a tank test | Stated explicitly in the thesis |
| Defect localisation | Project 2D findings into 3D using camera poses → defects as labelled regions on the model | Re-projection consistency: the same defect seen in several frames lands at the same 3D location (spread in model units) |
| Digital twin viewer | Web 3D viewer (three.js) in the dashboard: model, defect pins coloured by severity, click → evidence frames and report entry | Functional tests; frame rate in the browser |

### Phase 5: History and prediction, only where data allows (1–2 weeks) · S/C
| Task | Plan | Validation |
|---|---|---|
| Inspection comparison | Same asset, two inspections → new / grown / unchanged findings by component (uses Phase 1 DB and Phase 4 localisation) | Demonstrated on a repeat recording (e.g. two passes over the same tank object); otherwise only on clearly labelled synthetic fixtures |
| Trend projection | Linear/robust trend of a condition metric per component, only for ≥ 3 inspections | **No predictive accuracy is claimed** without real repeated data; the thesis presents it as a capability |

### Phase 6: Physical ROV integration (after hardware build) · per proposal
| Task | Plan | Validation |
|---|---|---|
| Hardware abstraction | The Phase 3 interfaces (`VideoSource`, telemetry, command sink) get Raspberry Pi 4 camera, tethered Ethernet and MAVLink-to-H743 implementations | Same tests as the virtual/SITL versions |
| Tank / small-scale test (proposal §6) | Record a known object with planted defects (painted rust patches, crack markings) | Detection and localisation accuracy against the known ground truth |

### Phase 7: Final validation and documentation (2 weeks) · M
End-to-end run: acquisition (virtual or physical) → A–C → detection → findings → DB → PDF report → dashboard
and twin. Measure the H1 sub-hypotheses (§4). Thesis chapters from `EXPERIMENTAL_REPORT.md`,
`HOW_IT_WORKS.md` and this roadmap; reproducibility check by a teammate with `REPRODUCE.md`.

---

## 6. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Frequent power cuts (9 unexpected shutdowns in 6 days) | Lost GPU time | Restart-safe study chain and logon auto-resume (done); a UPS is strongly recommended |
| 6 GB GPU | Limits model size and resolution | Batch 8 + 92 % memory cap (done); 640 px for video; YOLO11m only if it fits |
| No underwater crack / leak data | Two promised classes may stay uncovered | Phase 2 options; otherwise a stated limitation |
| No repeated inspections | Predictive analysis cannot be validated | Scope as in §4 |
| Licences | LIACi is CC BY-NC-SA, UIEB forbids redistribution | Academic use only; UIEB never committed (enforced in the download script) |
| Over-claiming | Examiner credibility | Use §4 wording; quote metrics with dataset and uncertainty |

## 7. Immediate next steps
1. Let UIEB finish; regenerate the report.
2. Phase 0: create the LSUI validation split and re-tune the selective rule on it.
3. Phase 1 in this order: database → component-aware findings → severity validation → recommendations → PDF report.
4. In parallel, Phase 2 data search for underwater cracks and leakage.
