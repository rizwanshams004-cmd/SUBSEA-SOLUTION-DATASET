# Dataset survey for defect detection (30 Nov 2026)

Why this survey exists: before spending more GPU time, we checked whether better training data exists for
the proposal's defect classes (corrosion, cracks, coating degradation, pipeline leakage, biofouling,
structural damage). Every dataset below was found online, and where its licence allows, downloaded to
`D:\FYP\data\external\<id>\raw`. We then inspected it with our own scripts: the images were actually opened,
and we counted duplicates and checked the annotations. Nothing here is copied into git.

Scripts (all restart-safe, all write to D:):
`scripts/download_external.py` (download, saves `provenance.json` with SHA-256 for each archive) ·
`scripts/inspect_external.py` (`inspection.json` and `contact_sheet.jpg` per dataset) ·
`scripts/prepare_external.py` (removes duplicates, groups images, makes leak-free splits:
`D:\FYP\data\prepared\<id>\split.json` + `stats.json`) ·
`src/uwinspect/detection/liaci_groups.py` (grouped LIACi split).

Terms used: **real** = photographed under water. **Tank** = real camera in a controlled tank. **In-air** =
not under water. **Tinted** = in-air photos recoloured to look like water. A **near-duplicate** is a 64-bit
difference hash within a Hamming distance of 6 (≤ 2 for the tinted crack set). A **group** is a set of images
that must stay in the same split: near-duplicates, the same source video, or the same source photo.

---

## 1. Summary: what we have now, per proposal defect class

| Proposal class | Best data we have | Environment | Size after cleaning | Labels | Usable for |
|---|---|---|---|---|---|
| Corrosion | LIACi `corrosion` | **real** (ship hulls, ROV) | 1 561 images (used split), corrosion in 178 | instance masks | main training + **only real-underwater test** |
| Corrosion + **severity** | Virginia Tech condition states | in-air (bridge steel) | 440 | masks: Fair / Poor / Severe (AASHTO / BIRM) | severity model; corrosion pre-training |
| Corrosion | Ostrava industrial; MaVeCoDD hull | in-air | 105; 75 | binary masks | corrosion pre-training (hull = right material, wrong medium) |
| Cracks | Zenodo underwater crack | **real** (masonry/concrete, laser dots) | 539 (113 exact duplicates removed) | binary masks | crack segmentation train + test |
| Cracks | Teng `Underwater_crack` (Mendeley) | real, mostly clear water / tank | 1 030 | binary masks | crack segmentation train + test |
| Cracks | Roboflow "Underwater Crack Detection" v11 | **tinted** (in-air concrete recoloured as water types) | 2 387 views of ~296 groups | boxes | crack pre-training only; **never as an underwater test** |
| Coating degradation | LIACi `paint_peel` | real | (in LIACi) | instance masks | main training |
| Biofouling | LIACi `marine_growth` | real | (in LIACi) | instance masks | main training |
| General / structural damage | LIACi `defect` | real | 65 images | instance masks | main training (rare class) |
| Pipeline leakage | Zenodo tank leak dataset | **tank** (real camera, dye + gas releases) | 699 frames from **11 videos** | image label leak / no-leak | leak classifier (per-video evaluation) |
| Deformation / dents | none found | — | — | — | documented limitation |

What changed compared with the proposal audit: **cracks and pipeline leakage now have real, licensed
underwater or tank data**, and **corrosion severity now has expert-guideline labels** (in-air). We found no
open underwater dataset for deformation or dents, and none with repeated inspections of the same structure
(needed for predictive analysis; see §5).

---

## 2. Downloaded and verified

| id | Source · licence | Verified environment | Raw → after cleaning | Problems found by inspection | Decision |
|---|---|---|---|---|---|
| `uwcrack_zenodo` | [Zenodo 24555176](https://zenodo.org/records/24555176) · CC BY 4.0 | real underwater, 1280×572 and 1920×1080, laser scale dots | 654 → 539 | **Official split invalid: all 113 test images are byte-identical copies of training images**; 446 near-duplicate pairs; crack ≈ 3 % of pixels | use our grouped split (375/82/82) |
| `uwcrack_kaggle_ren` | [Mendeley g962rbm77b](https://data.mendeley.com/datasets/g962rbm77b/1) (S. Teng) · CC BY 4.0. Kaggle `renshuddd/underwater-crack` is the same file, re-uploaded | real, 512×512, mostly clear water | 1 037 → 1 030 | 5 exact duplicates, 626 near-duplicate pairs; no official split | prepared as `uwcrack_teng` (720/155/155); cite Teng |
| `uwobjcrack_kaggle_sam` | [Kaggle samarth27112004](https://www.kaggle.com/datasets/samarth27112004/object-and-crack-detection-underwater-dataset) · Apache-2.0 | an **aggregate** of TrashCan, underwater trash, EUVP, in-air concrete cracks and the Roboflow crack set below | 91 654 files | Only the crack part is relevant to us | only the crack part is used |
| ↳ crack part | [Roboflow arjun-elh2g/underwater-crack-detection-owcch v11](https://universe.roboflow.com/arjun-elh2g/underwater-crack-detection-owcch/dataset/11) · CC BY 4.0 | **tinted** in-air concrete: file names `001_agua_clara`, `001_agua_turbia_gris` = one photo shown as several water types, rotated | 2 393 → 2 387 | Only 942 distinct file stems; **597 source photos appear in more than one official split** (1 892 test–train near-duplicate pairs) | prepared as `uwcrack_roboflow_tinted`, grouped by source number (1 664/361/362). Pre-training only |
| `uwleak_zenodo` | [Zenodo 16899246](https://zenodo.org/records/16899246) · CC BY 4.0 | tank: steel frame, dye plume and gas bubbles, 3200×1800 | 699 (349 leak / 350 no-leak) | Frames from **11 videos**; 8 videos contain both classes. Random image splits would test on frames of training videos | split by video (7/2/2 videos); report **leave-one-video-out** results, since 2 test videos are too few for one fixed split |
| `corrosion_vt_cs` | [Virginia Tech 10.7294/16624663](https://doi.org/10.7294/16624663) · CC0 (README) | in-air bridge steel (VDOT reports) | 440 (+440 originals at full size) | Clean (1 near-duplicate pair; no test–train duplicates). Colours from the bundled guideline: Fair = red, Poor = green, Severe = yellow, background = Good | prepared (308/66/66). **Severity source** |
| `corrosion_ostrava` | [Zenodo 11235637](https://zenodo.org/records/11235637) · CC BY 4.0 | in-air industrial steel, 2048×2048 | 105 | clean; corrosion ≈ 26–31 % of pixels | prepared (73/16/16) |
| `hull_corrosion_mavecodd` | [Mendeley ry392rp8cj](https://data.mendeley.com/datasets/ry392rp8cj/1) · CC BY 4.0 | in-air ship hulls in dry dock | 75 pairs | labels saved as **JPEG**, so mask values are noisy and must be thresholded | prepared (53/11/11) |
| `yolo26_liaci_code` | [Zenodo 23337632](https://doi.org/10.5281/zenodo.23337632) (Bulnes Jiménez et al.) · MIT | code + frame-group assignment for LIACi corrosion | 28 groups over 261 images | used to cross-check our LIACi grouping (§3) | reference only |
| `hull_kaggle_dhinesh` | Kaggle `dhineshbabbu/hull-inspection-for-ship` · MIT | web thumbnails (100×100 to 300×200) | 895 | 368 exact duplicates, unknown provenance, class ids inconsistent (0 and 85) | **rejected** |

Already in the repository from earlier work (in-air, CC BY 4.0 Roboflow exports, see `datasets/README.md`):
`corrosion_bi3q3` (RF100: corrosion, crack, slippage), `bgc-1`, `rust-trysm`, plus the Kaggle rust/corrosion
classification sets. These are lower quality than the sets above (some contain AI-generated images, e.g.
`…-corrosion-Clear-border-realistic-masterpiece…`), so we would use them last, if at all.

---

## 3. Leakage findings (why official splits were replaced)

| Dataset | Official split | Measured leakage | Our split |
|---|---|---|---|
| **LIACi** | authors' `train_test_split.csv` (1 370 / 191) | 97 % of test frames have a training frame within ±2 frame numbers; median nearest-train similarity 0.864 | grouped by scene (below): **8 %** within ±2 (frames on the other side of a scene cut), similarity 0.83 |
| Zenodo underwater crack | 434 / 107 / 113 | 113 / 113 test images byte-identical to training images | grouped, 0 cross-split near-duplicates |
| Roboflow tinted crack | 1 200 / 769 / 424 | 597 source photos in more than one split | grouped by source photo |
| Leak (tank) | none (frame folders) | consecutive video frames | grouped by video |

**LIACi grouped split** (`configs/splits/liaci_grouped_seed7.json`, built by
`detection/liaci_groups.py`). Frames are ordered by number. A new segment starts where the cosine similarity
of consecutive frames (ResNet-101 features shipped with LIACi) drops below 0.6; this gives 72 segments.
Segments that look alike (95th percentile of their cross-similarities ≥ 0.85) are merged into groups
(union–find), and whole groups are assigned to splits. The seed was chosen by a rule fixed beforehand that
uses label counts only, with no model trained or run: among seeds 0–11, take the one with the most corrosion
images in the smaller of val/test, subject to ≥ 7 defect images in each. The result is seed 7:

| split | images | groups | corrosion instances | defect | paint peel | marine growth |
|---|---|---|---|---|---|---|
| train | 1 071 | 31 | 218 | 69 | 3 087 | 1 509 |
| val | 239 | 12 | 105 | 11 | 507 | 328 |
| test | 251 | 6 | 211 | 16 | 349 | 553 |

Cross-check with the YOLO26 study's 28 corrosion groups: 69 % of their same-group image pairs are also in
one of our groups. Limitations: only 6 groups in test, so the test score has a large variance. The final
thesis numbers should therefore come from **grouped 5-fold cross-validation** (as in the YOLO26 study), with
the single split used for screening. Scores on this split are expected to be **lower** than on the official
split. That drop is the honest number, not a regression.

---

## 4. Found but not downloaded

| Candidate | Why not (yet) | What is needed |
|---|---|---|
| Roboflow Universe: [Corrosion Detection in Subsea Pipelines](https://universe.roboflow.com/corrosion-detection-zvmog/corrosion-detection-in-subsea-pipelines) (153 imgs, severity classes) · [under water ship maintainer](https://universe.roboflow.com/annotations-j4ui0/under-water-ship-maintainer) (biofouling, corrosion, paint damage, structural damage) · [DetectBiofouling](https://universe.roboflow.com/practical-awqez/detectbiofouling) (CC BY 4.0) · [Biofoulling](https://universe.roboflow.com/mosess-workspace-ztwut/biofoulling) (500 imgs, light/medium/heavy) · [underwater-bot](https://universe.roboflow.com/underwater-bot/underwater-bot-v9ddq) · [crack 2](https://universe.roboflow.com/crack-detection-underwater/crack-2-2dr4e) (CC BY 4.0) | Roboflow downloads need an API key tied to an account; we cannot create accounts on your behalf | **You:** create a free Roboflow account, put the key in `D:\FYP\.cache\roboflow_key.txt` (never in git). Then each set gets the same inspection (environment, duplicates, licence) |
| SubPipe (AUV pipeline, 647 RGB masks) | only labels the *pipeline*, no defects | useful later for pipeline-following, not defects |
| NTUA hull fouling (504 imgs, soft/hard fouling), NZ MPI fouling (10 263 imgs, 0–5 level of fouling), Khalifa University net-pen (holes, biofouling), JingyueYuan / dam underwater crack sets (1 835 imgs, 14 videos) | no public download found | email the authors (supervisor's name helps); not on the critical path |
| DamCrack (11 288), DamSegment (3 500), SDNET2018 | in-air concrete | only if more crack pre-training is needed |
| Gas-leak bubble benchmarks (8 622 imgs; 30 000 synthetic) | full text / data not available | — |

### 4b. Second search round (30 Nov 2026): corrosion, coating, biofouling, deformation, pipeline damage

Newly found and **being downloaded** (licence checked through the repository APIs):

| id | Source · licence | Environment | Content | Use |
|---|---|---|---|---|
| `biofouling_mannix` | [figshare 26537158](https://doi.org/10.6084/m9.figshare.26537158) (Mannix et al.; Bloomfield et al., *Sci. Rep.* 2021) · CC BY 4.0 | **real underwater**: in-water hull surveys (~300 vessels, AU / NZ / US) + ROV video of 2 vessels | ~10 000 images, **image-level** fouling severity (SLoF 0–2), **paint quality 1–3**, niche areas, original LoF 0–5; expert and crowd agreement subsets | biofouling-severity and coating-condition classifiers; real ROV video for the virtual-ROV mode. Possibly overlaps the NZ MPI images (to be checked) |
| `anode_inesctec` | [INESC TEC nis-2024-005](https://doi.org/10.25747/waw7-2f33) (Dionísio, Leite, Pinto 2024) · CC BY-SA 4.0 | **real sea** (ATLANTIS test centre, DURIUS buoy) + indoor pool sessions | 18 230 images, YOLO boxes of sacrificial anodes; the DURIUS buoy filmed on several dates Jul–Oct 2023 | component detection (anode) for component-aware risk; the dated buoy sessions are the **only repeated-inspection series of one man-made asset** found (short, no defect labels) |

Found, not downloaded: Roboflow `hitish/ship_hull` (412 imgs: defect, corrosion, anode, bilge keel, marine growth),
`object-detection-gzp0r/pipeline-image-detection` (anode, flange, **free span**), `threeteatree/subsea-pipeline`,
`segmentocean/anode_seg`, `hull-scan-ai/hull-inspection` (hull zones): all need the Roboflow key and a check of
the environment. IEEE DataPort *Marine Fouling Images* (CC BY 4.0, needs a subscription). Ifremer *Eiffel Tower*
deep-sea repeat survey 2015–2020 (CC BY-NC-ND; natural vent, poses only), a possible change-detection demo.
Checked and of low value: VAROS (synthetic, no defects), UCT ship-hull vinyl (printed hull in a tank, no labels),
AURA (harbour wall anomalies = fish, not damage), Cooperamos UJI pipes (pipe parts only).

Confirmed **dead ends** (reported as such in the thesis): ULTIR underwater corrosion/crack set (links return 404;
cite O'Byrne & Pakrashi 2017 as unavailable); offshore marine-growth sets of Mai et al. 2025 (commercial),
Gormley et al. 2018 (industry footage); PPG coating set (Yu et al. 2022); Korean hull-fouling ROV set (no data
statement); mooring-chain corrosion (not public); subsea pipeline event sets of N-Sea / Fugro papers (not public);
pipeline sonar with free-span / burial labels (none); HAUV multi-session hull surveys (never released).

### 4c. Third search round (30 Nov 2026): structural deformation and coating degradation

| id / name | Source · licence | Environment | Content | Status |
|---|---|---|---|---|
| `dent_car_zenodo` | [Zenodo 16654735](https://zenodo.org/records/16654735) (Baig 2025) · CC BY 4.0 | in-air, car body panels | 2 241 images, boxes "dent" | **prepared**: 289 exact duplicates removed (13 %), grouped split 1 366 / 293 / 293, 0 cross-split near-duplicates; G13 queued |
| `dent_dlr_plates` | [Zenodo 17900121](https://zenodo.org/records/17900121) (vom Schemm, DLR 2025) · MIT | in-air, painted metal plates (specular reflection) | plates part of > 6 000 labelled dent images (3.8 GB) | downloading; label format to check |
| `coating_twi_iso4628` | [Mendeley v8dv2wm6td](https://doi.org/10.17632/v8dv2wm6td.1) (TWI, Melton 2021) · CC BY 4.0 | in-air coated panels (immersion, salt spray, **offshore**, coastal exposure) | 321 photos; rust rated per ISO 4628-3 (to verify) | downloading; the only public set tied to an ISO 4628 grade. File names repeat across folders, so clashing names get an ID prefix |
| `paint_defects_hf` | [HF imaadd05/paint-defects-roboflow-main](https://huggingface.co/datasets/imaadd05/paint-defects-roboflow-main) · CC BY 4.0 | in-air, building façades | 665 images: spalling 1 026, crack 742, paint defect 453, delamination 202 | downloaded; low relevance (concrete façades), not trained |
| Coating Defect Detection (UPV/AIMEN) | [Zenodo 15166405](https://zenodo.org/records/15166405) · CC BY 4.0 | in-air, painted wind-tower steel | 2 697 images, 17.8 GB; painting-process defects (inclusion, pinhole, scratch) | not downloaded: process defects, not ageing |
| AIRSD (aircraft skin) | paper arXiv 2506.10505, Google Drive | in-air | 8 091 images incl. dent, wrinkle, **paint peeling** | licence not stated: not used |
| Sewer-ML | vap.aau.dk/sewer-ml (request form) | real in-pipe CCTV | 1.3 M images, includes **Deformation** label | licence unclear, request only |
| CarDD, container-damage (Roboflow), STEEL-3dPointClouds | various | in-air / synthetic | dents, bent members | research-only licence, API key, or no images |

Confirmed gaps after three searches: **no public underwater dent / deformation imagery**, and **no dataset graded
on ISO 4628-2 (blistering), -4 (cracking) or -5 (flaking)**. Dead ends: Pardubice ISO 4628-8 panels (on request),
Yin et al. BMVC 2021 rating set, UMaine corrosion rating DB (link dead), SteelBlastQC (not released), synthetic
hull coating-peeling set (Ocean Eng. 365, not released). Consequence for the thesis: deformation is covered only by
an **in-air** dent detector (G13), whose underwater performance cannot be measured. It is opt-in in the
platform, and its findings are labelled as coming from an in-air model.

---

## 5. What no dataset provides (stays a limitation, no fabricated data)

* **Repeated inspections of the same structure with defect labels**: none found, so predictive analysis cannot
  be validated on real data. MaVeCoDD contains 2019 and 2020 dry docks, but its authors state that it has no
  image sequences. ANODE's dated buoy sessions repeat one asset but carry no defect labels.
* **Underwater deformation / dents / buckling**: none found, underwater or on hulls and pipes (second search
  confirmed). This is the clearest data gap.
* **Pipeline damage** (free spans, exposure, coating damage): only one small unverified Roboflow set with a
  free-span class.
* **Expert severity on underwater corrosion**: LIACi gives an ISO 4628-3 Ri grade per image; per-defect
  severity labels exist only in-air (Virginia Tech).
* **Metric 3D ground truth for ROV inspection of structures**: Aqualoc has COLMAP pseudo ground truth only.

---

## 6. Revised GPU training roadmap (replaces the Phase 0 screening plan)

The Phase 0 screening (`scripts/run_phase0.py`) was planned on the **leaky official LIACi split**, so its
validation decisions would partly measure memorisation of neighbouring frames. It is on hold and has been
removed from the after-reboot auto-start. Revised order, one GPU job at a time, all model selection on
validation splits, each test split used once per final model:

| # | Experiment | Data | Model | GPU estimate (GTX 1660 S) | Decision rule (fixed now) |
|---|---|---|---|---|---|
| G1 | **Re-baseline on the grouped LIACi split** | LIACi grouped seed 7 | YOLO11s-seg 640 px, 40 ep, same recipe as R1 | ~2.5 h | none, this is the new reference |
| G2 | Phase 0 screening repeated on the grouped split: repeat-factor sampling, class-weighted loss, 1024 px | LIACi grouped | as G1 | ~3 × 2.5 h (1024 px ≈ 5 h) | keep a change if val criteria mask mAP50-95 rises ≥ 0.005 |
| G3 | **Sequential transfer for corrosion**: pre-train on in-air corrosion (VT + Ostrava + MaVeCoDD, mapped to one `corrosion` class), then fine-tune on LIACi | prepared in-air sets → LIACi grouped | YOLO11s-seg | ~1 h + 2.5 h | adopt if val **corrosion** AP rises ≥ 0.01 over the best of G1/G2 |
| G4 | **Crack segmentation** (new capability) | Zenodo + Teng real cracks; optional pre-training on tinted Roboflow crack | YOLO11s-seg, 1 class | ~1.5 h (+0.5 h pre-train) | tinted pre-training kept only if real-crack val mask AP rises ≥ 0.01; tested on each real set separately |
| G5 | **Leak classifier** (new capability) | tank leak, by video | small CNN (ResNet-18 / YOLO11n-cls) | 11 folds × ~3 min | report leave-one-video-out accuracy, precision, recall; no single-split claim |
| G6 | **Corrosion severity** (Fair / Poor / Severe) | Virginia Tech | segmentation, 3 classes + background | ~1 h | per-class IoU and confusion vs expert labels; on LIACi only as a qualitative transfer check (in-air → underwater) |
| G7 | Final: best LIACi configuration, **3 seeds × grouped 5-fold** | LIACi | — | ~5 × 3 × 2.5 h ≈ 37 h, run unattended | mean ± std; claim differences larger than the seed spread only |
| G8 | Enhancement for detection, re-checked on the grouped split (original vs UVE-Net-s vs selective) | LIACi grouped | best recipe | ~3 × 2.5 h | same rule as G2 |
| G4b, G4c | crack: initialised from the LIACi model (underwater transfer); detector trained on **tinted** cracks only, tested on real crack boxes (synthetic → real gap) | crack sets | YOLO11s | ~1.5 h | val crack AP vs G4a |
| G9 | **Unified** model: LIACi 10 classes + crack in one network | LIACi grouped + real cracks | YOLO11s-seg, 11 classes | ~1.5 h | per-class val AP vs the specialised G1 (LIACi) and G4a (crack) |
| G10 | Fouling severity SLoF 0/1/2 | biofouling_mannix, **split by vessel** | YOLO11s-cls 224 px | ~1 h | accuracy, macro F1, quadratic-weighted kappa vs the majority-class baseline (76 % SLoF0) |
| G11 | Paint quality 1/2/3 | same | YOLO11s-cls | ~1 h | same |

| G12 | Sacrificial-anode detector | ANODE, split by **session** (train: dives Jul–27 Sep + pool 18 Sep; val: 12 Oct; test: 13 Oct + pool 8 Nov) | YOLO11s det | ~1.5 h | box AP on val; see the caveat below |

**ANODE caveat (measured).** All sea sessions film the same DURIUS buoy, so even a chronological split leaves
**815 640 near-duplicate image pairs between splits** (dHash distance ≤ 6; ~1.2 % of all train–test pairs).
G12 therefore measures *re-detection of the same anodes on a later inspection*, the realistic re-inspection
case, and is **optimistic for a structure the model has never seen**. It must be reported as such.
Preparation: the 8 Nov pool images are shipped twice (367 duplicates removed), and the 15-image sample folder is
a subset; 18 230 unique images remain, as stated in the dataset's readme.

Queue as launched (30 Nov 2026, 01:56; each driver waits for the previous one and resumes after a power
cut): `run_g_study.py` (G1, LSUI val benchmark, rule study, G2) → `run_ext_study.py` (G3a/b, G4a/b/c, G5,
G6, G9) → `run_ext2_study.py` (G10, G11, G12). Biofouling preparation: 28 exact duplicates removed; the official
split put 20 of its 34 validation vessels in training as well, so we split by vessel (204 / 54 / 50 vessels,
7 373 / 1 431 / 1 431 images, no vessel and no near-duplicate shared between splits).

G1 to G6 take about 20 GPU-hours and answer the dataset question directly. G7 is the long run, and it only
starts once the recipe is fixed. Physically based underwater augmentation of in-air images (Jerlov water
types, PHISWID-style) is an option for G3/G4 if plain transfer does not help. It would be reported as an
augmentation, never as underwater data.

---

## 7. Licences and attribution

All used sets permit research use: CC BY 4.0 (attribute: Zenodo crack authors, S. Teng, Roboflow user
arjun-elh2g, leak dataset authors, Ostrava authors, MaVeCoDD authors), CC0 (Virginia Tech; citation
requested), MIT (YOLO26 code), Apache-2.0 (Kaggle aggregate). LIACi is CC BY-NC-SA (non-commercial). UIEB
must not be redistributed. None of the data is committed to git; `provenance.json` next to each download
records source, licence and SHA-256.
