# Master progress tracker (proposal = master roadmap)

One line per commitment in the approved proposal. Update this file whenever a status changes. Statuses are
checked against code, tests and result files on disk, never estimated. Status words:
**Done** (implemented, tested, evaluated on real data) · **Partial** · **Not started** ·
**Limitation** (cannot be validated with available data; reported as such).
Last update: 30 Nov 2026. Detail: `PROPOSAL_AUDIT_AND_ROADMAP.md` (phases), `DATASET_SURVEY.md` (data, GPU plan).

| # | Proposal commitment | Status | Evidence / latest result | Next step |
|---|---|---|---|---|
| 1 | Video acquisition from ROV | Partial | Stage A: recorded files, SHA-256, timestamps | Phase 3 `VideoSource` (file / webcam / RTSP) |
| 1b | Virtual ROV mode | Not started | — | Phase 3: replayed real video + simulated telemetry; ArduSub SITL link |
| 2 | Image enhancement | Done | 6 branches + safety checks; LSUI 400 and **UIEB 400 finished** (UVE-Net best PSNR on both: 20.42 / 19.55 dB) | — |
| 2b | Selective enhancement | Partial | rule under-performs (LSUI 18.26 vs UVE-Net 20.42 dB; UIEB 18.08 vs 19.55) | rule comparison on LSUI **validation** split (`lsui_val_400_seed1`, CPU/GPU light) |
| 2c | Scientific evaluation of enhancement | Done | LSUI + UIEB with bootstrap CIs and Wilcoxon tests; RAFT temporal test on 5 real videos | — |
| 3a | Corrosion detection | Partial | LIACi corrosion AP 0.07 (official split, which leaks) | G1 re-baseline on grouped split, then G2, G3 (in-air transfer) |
| 3b | Crack detection | Partial (data ready) | real underwater crack data found, cleaned and split (Zenodo 539, Teng 1 030) | G4 crack segmentation |
| 3c | Coating degradation | Partial | LIACi paint peel AP 0.23 | G1/G2 |
| 3d | Pipeline leakage | Partial (data ready) | tank leak data, 699 frames / 11 videos, split by video | G5 leave-one-video-out classifier |
| 3e | Biofouling | Partial | LIACi marine growth AP 0.16 | G1/G2; Roboflow sets need an API key |
| 3f | Structural damage / deformation | Partial / Limitation | LIACi generic `defect` (65 images); no deformation data exists | report as limitation |
| 4 | Severity (low / medium / high) | Partial | area rule; Ri grade agrees on 39 % of rusted images. **Expert-guideline severity data found** (VT Fair/Poor/Severe) | G6 severity model; validate against expert labels |
| 5 | Condition assessment | Not started (visual rating only) | per-image Ri grade | Phase 1 condition rating per component / clip |
| 6 | Risk prioritisation | Partial | P1–P3 rule, not component-aware | Phase 1 component-aware risk |
| 7 | Maintenance recommendations | Not started | — | Phase 1 rule table with cited sources |
| 8 | 3D reconstruction | Not started | SIFT-inlier readiness proxy only | Phase 4 COLMAP on keyframes |
| 9 | Digital twin, defect localisation | Not started | — | Phase 4 |
| 10 | Historical inspection records (DB) | Not started | inspection folders only | Phase 1 SQLite |
| 11 | Predictive analysis | Limitation | no repeated-inspection dataset exists (survey §5) | change detection demo on labelled fixtures only |
| 12 | Automated inspection report (PDF) | Partial | research report + per-video HTML | Phase 1 client PDF |
| 13 | Surface monitoring dashboard | Partial | Streamlit, 11 pages (http://localhost:8501) | Phase 3 live view |
| 14 | Physical ROV integration | Not started (hardware) | — | Phase 6 |
| H1 | AI-assisted ROV vs diver inspection | Not started | reworded into H1a–c (audit §4) | Phase 7 |

## Data and evaluation hygiene (cross-cutting)

| Item | Status |
|---|---|
| LIACi leakage-safe split | **Done**: `configs/splits/liaci_grouped_seed7.json` (97 % → 8 % of test frames with a train frame within ±2) |
| External datasets: verified, de-duplicated, grouped splits | **Done** for 7 sets (`D:\FYP\data\prepared`), 0 cross-split near-duplicates |
| Multiple seeds / cross-validation | Planned (G7: 3 seeds × grouped 5-fold) |
| GPU tests skip cleanly without CUDA | Open |
| Roboflow datasets | Blocked: needs your free Roboflow API key |
