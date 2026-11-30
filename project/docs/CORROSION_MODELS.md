# Corrosion detection with existing trained research models: reproduction, underwater evaluation, integration

Study of 30 Nov 2026. No model was trained or fine-tuned. Every external model was downloaded with its original
weights and run with its authors' code or protocol. Its **published** result was **reproduced** where the
authors' test data exist, and it was then evaluated **independently** on our leakage-checked underwater data
alongside our own G1 detector. Everything external lives in `D:\FYP\external_models\` (repositories at a
recorded commit, weights, isolated environments in `D:\FYP\envs\`); nothing external is committed to git.

## 1. Inventory of the repositories (step 1)

| # | Repository / source (commit) | Architecture | Trained weights | Training / test data | Environment | Licences | Used? |
|---|---|---|---|---|---|---|---|
| 1 | [matejfric/corrosion-segmentation](https://github.com/matejfric/corrosion-segmentation) @ 5af4a65 (M. Frič) | 50 smp models: UNet / UNet++ / DeepLabV3+ / FPN, ResNet & EfficientNet encoders | **yes**, DagsHub MLflow registry `matejfric/corrosion` (anonymous read) | in-air industrial steel, *Corrosion in Industrial Complexes in Ostrava* (Zenodo 11235637, CC BY 4.0), 256 px, threshold 0.5 | pickled with Python 3.10.12, torch 2.2.1, cloudpickle 3 → env `ostrava310` | data CC BY 4.0; **no licence file** for code or weights (used locally for evaluation only, not redistributed) | **yes** |
| 2 | [StuvX/SpotRust](https://github.com/StuvX/SpotRust) @ 317cf51 (W. Nash) | HRNetV2 (deterministic ensemble, MC-dropout, variational) | Google Drive: 4.35 GB / 487 MB / 521 MB | private industry dataset (**not public**) | torch 1.7.1 | MIT | not yet: no test data to reproduce; weights not downloaded in this pass |
| 3 | [kvrishwanth1800-cmd/corrosion-inspect](https://github.com/kvrishwanth1800-cmd/corrosion-inspect) @ e60592c | YOLOv11-seg | **no** (not published) | Roboflow "Corrosion Segmentation" (6 788 images) | – | – | no: no weights |
| 4 | [aziz-hizem/spiderbot-rust-detection](https://github.com/aziz-hizem/spiderbot-rust-detection) @ d077206 | YOLOv8n / YOLO11n / **YOLO11s** detection | **yes**, in repo (`models/`) | in-air Roboflow sets (CorrosionLabNEO for v3) | Ultralytics | code MIT; data CC BY 4.0 / MIT; Ultralytics AGPL-3.0 | **yes** (v3) |
| 5 | [TheShreyanshiDwivedi/corrosion-detection](https://github.com/TheShreyanshiDwivedi/corrosion-detection) @ 943964e | DeepLabV3+ (ResNet) + **YOLO26m-seg** | **yes** (Git LFS) | Virginia Tech corrosion condition states (in-air bridge steel, 396 / 44) | Ultralytics ≥ 8.4 | no licence file | **yes** (YOLO26m-seg) |
| 5a | ↳ its four DeepLabV3+ files are **byte-identical** (SHA-256) to the official release of **Bianchi & Hebdon**, [10.7294/16628668](https://doi.org/10.7294/16628668) (CC0), code [beric7/corrosion_cs_classification](https://github.com/beric7/corrosion_cs_classification) @ f3d098b (Apache-2.0) | DeepLabV3+ ResNet-50, 4 states (good, fair, poor, severe) | **yes** | VT corrosion condition states (10.7294/16624663, CC0) | torch 1.7.1 originally | CC0 / Apache-2.0 | **yes**, credited to Bianchi & Hebdon |
| 6 | [nathanael-denis/QuantiCorr](https://github.com/nathanael-denis/QuantiCorr) | ResNet on harmonic-radar **spectrograms** | yes | radar IQ samples | – | GPL-3.0 | **no: not an image model** |
| 7 | [wlsdzyzl/CorrosionDetection](https://github.com/wlsdzyzl/CorrosionDetection) @ 45efb59 | ResNet classifier + UNet | **no** | web images, small self-annotated set | – | none | no: no weights |
| 8 | [Ishfaz/Open-world … LIACi](https://github.com/Ishfaz/Open-world-Semantic-Segmentation-for-Underwater-Shiphull-Inspection-on-LIACi-dataset) @ c1865ec | dual-decoder ResNet-34 (open-world) | **no** | LIACi | torch ≥ 1.8 | none | no: no weights |
| 9 | [AbubakarAliyuBadawi/…LIACi](https://github.com/AbubakarAliyuBadawi/Underwater-ship-hull-Inspection-using-LIACi-dataset) @ aaad6fb | same framework | **no** | LIACi; reported IoU table omits corrosion | – | none | no: no weights |
| 10 | [rukai2574/uw_nriqa](https://huggingface.co/rukai2574/uw_nriqa) @ 9dceeaf (HF) | YOLOv8n-seg, YOLOv10n-det, YOLO12n-seg on LIACi (10 classes incl. corrosion) | **yes** | **LIACi official split** (eval = the 191 official test images) | Ultralytics | Apache-2.0 | **yes**, with a leakage flag (§3) |
| 11 | *Found by our search:* **Bulnes Jiménez et al.**, "Underwater Corrosion Detection with YOLO26", weights [Zenodo 23338086](https://doi.org/10.5281/zenodo.23338086) v3.0, code [Zenodo 23337632](https://doi.org/10.5281/zenodo.23337632) | YOLO26 n / m / l, direct and sequential transfer, 90 nested-CV fold models | **yes** (SHA-256 verified) | **underwater LIACi** corrosion pool (261 images), frame-index-grouped 3 × 5 CV | **Ultralytics 8.4.5 required** → env `yolo26_845` (Python 3.9.13, torch 2.8.0) | weights **CC BY-NC 4.0**, code MIT | **yes** |
| – | Also found, not used in this pass: Ventalik/segformer_rust (licence "other", unnamed data), Decizez/yolov-corrosion-detection (MIT, Roboflow rust), AECIF-Net (Google Drive, no licence), several Hugging Face uploads without cards or licences | | | | | | documented only |

## 2. Reproduction of published results (step 3)

| Model | Authors' test data | Protocol (theirs) | Published | **Reproduced** | Notes |
|---|---|---|---|---|---|
| Bianchi & Hebdon DeepLabV3+ **L2** | VT official Test, 44 images | `metric_evaluation.py` unchanged: square centre crop → 512, per-image **weighted** F1 / Jaccard over 4 classes incl. background | F1 86.67 % | **F1 88.20 %**, weighted IoU 0.826 | the other three checkpoints 87.2–87.9 %. Per-class F1 (pooled): background 0.96, **fair 0.65, poor 0.58, severe 0.24**: the headline is dominated by background. The GitHub README credits the *weighted-CE* model with 86.67 %, the model README the *L2* model. Only changes: `weights_only=False` (torch ≥ 2.6) and a shim for the removed `torchvision.models.utils` |
| TheShreyanshiDwivedi YOLO26m-seg (VT) | VT Test 44 = their `yolo_dataset_clean` val | `model.val(split="val")` defaults | mask P 0.216, R 0.273, mAP50 0.195, mAP50-95 0.0785 | mask P 0.208, R 0.390, **mAP50 0.197, mAP50-95 0.0788** | mAP within 0.002; the P/R operating point differs between Ultralytics versions. Two earlier checkpoints of the same repository: mAP50 0.115 and 0.130 |
| Frič UNet++ **EfficientNet-B3** (Ostrava) | Ostrava Test (15 image-mask pairs) | test transform (256 px, nearest), sigmoid > 0.5, per-image binary Jaccard / F1, mean | Jaccard 0.8714, F1 0.9292 | **Jaccard 0.8714, F1 0.9292** | exact. Chosen with UNet++ ResNet-34 / ResNet-101 by the authors' **validation** Jaccard |
| Frič UNet++ ResNet-34 / ResNet-101 | same | same | 0.8079 / 0.8294 | 0.7120 / 0.7801 | **not reproduced**: these runs date from 7 Apr 2024, six weeks before the dataset was published (21 May 2024), so they were most likely scored on a pre-release split. The B3 run (19 May 2024) matches exactly |
| uw_nriqa YOLOv8n-seg pretrained / from scratch (LIACi) | their bundled 191 LIACi images + labels | `model.val` defaults | box mAP50 0.5681 / 0.2946, mask 0.4928 / 0.2087 (all classes) | box 0.578 / 0.303, mask 0.495 / 0.214 | close. **Corrosion class alone: mask AP50 0.078 / 0.003** |
| Bulnes Jiménez YOLO26 (LIACi), checkpoints | their 261-image pool, rebuilt with their conversion | Ultralytics 8.4.5, imgsz 640, conf 0.001 | – | fold r0/f0 Medium: **22 / 22** released confident detections (score ≥ 0.25) reproduced at IoU ≥ 0.9, median score difference 0.019 | our rebuilt ground truth equals theirs (same box counts, coordinates within 1.5e-6); image bytes differ (JPEG re-encoding), hence the small score differences |
| Bulnes Jiménez YOLO26 (LIACi), headline | out-of-fold, grouped | their `r1.nested_eval` on their released predictions | Medium direct OOF mAP50 0.167 | **0.1665** (exact) | see below |
| SpiderBot YOLO11s (v3) | CorrosionLabNEO test (Roboflow) | – | mAP50 0.624 | **not reproduced**: the test set needs a Roboflow API key | evaluated underwater only |

Bulnes Jiménez YOLO26 headline: their `r1.nested_eval evaluate` on their released predictions gives YOLO26-M direct, single-pass out-of-fold mAP50 **0.1706 / 0.1571 / 0.1718** (repeats 0-2), mean **0.1665**, equal to their released summary (0.1665) and the published 0.167; with TTA 0.194. **Reproduced exactly.**

## 3. Leakage check: have the external models seen our evaluation images? (step 4)

| Model | Trained on | Overlap with our grouped evaluation images | Consequence |
|---|---|---|---|
| uw_nriqa (3 LIACi models) | LIACi **official** train split | **206 / 239** val and **232 / 251** test images were training images; all 33 unseen val images have an official-train frame within ±2 | LIACi scores measure memorisation: excluded from selection |
| YOLO26 LIACi folds | 80 % of their 261-image pool per fold, grouped in runs of at most 15 frames | each of our images is predicted by the fold model that did not train on it, but that model trained on other frames of the same scene: **221 / 239** val and **248 / 251** test images | scene-level leakage: LIACi scores optimistic (consistent with the authors' own temporal-buffer result, 0.167 → 0.097 at B = 30 frames) |
| VT DeepLabV3+, VT YOLO26m-seg, Ostrava UNet++, SpiderBot | in-air data only | none | clean; they measure in-air → underwater transfer |
| G1 (ours) | our grouped train split | none (whole scene groups held out) | clean |

On the 33 val images uw_nriqa never trained on (9 expert instances): instance AP50 0.119 (v8n-seg), box AP50 0.235 (v10n-det), G1 0.059; the full-set 0.467 / 0.808 collapse once the images were not in training. Nine instances are too few to rank models.

## 4. Independent underwater evaluation (steps 4 and 5)

Data: LIACi scene-grouped **validation** split (selection) and **test** split (evaluated once). Expert corrosion polygons as ground truth. Every model at its own training resolution and preprocessing; AP from the full score range (conf 0.001), masks at score ≥ 0.25. Metrics are task-appropriate: pixel metrics only for mask-producing models, box AP for every model with boxes, region recall = expert instance ≥ 50 % covered. Code: `src/uwinspect/benchmark/corrosion.py`, `scripts/corrosion_bench_*.py`; raw results in `D:\FYP\workspace\benchmarks\corrosion\`.

### Original images (all metrics at the model's own threshold; AP from the full score range)

| model | task | training data | pixel IoU | pixel F1 | pixel P | pixel R | instance AP50 | AP50-95 | box AP50 | region recall (≥50 %) | FP regions / image | image P / R | ms / image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1_ours | instance seg, 10 LIACi classes | underwater: LIACi grouped train (ours) | 0.105 | 0.190 | 0.253 | 0.152 | 0.089 | 0.039 | 0.091 | 0.181 | 0.11 | 0.47 / 0.33 | 53 |
| uwnriqa_v8nseg_pre | instance seg, 10 LIACi classes | underwater: LIACi OFFICIAL train (has seen 206/239 of these val images) | 0.339 | 0.506 | 0.543 | 0.474 | 0.467 | 0.230 | 0.539 | 0.533 | 0.15 | 0.76 / 0.69 | 61 |
| uwnriqa_v8nseg_scratch | instance seg, 10 LIACi classes | underwater: LIACi OFFICIAL train (seen) | 0.000 | 0.000 | – | 0.000 | 0.016 | 0.004 | 0.016 | 0.000 | 0.00 | – / 0.00 | 59 |
| uwnriqa_v10ndet_pre | box detector, 10 LIACi classes | underwater: LIACi OFFICIAL train (seen) | n/a | n/a | n/a | n/a | – | – | 0.808 | n/a | n/a | 0.90 / 0.88 | 20 |
| yolo26_liaci_m_direct_oof | box detector, corrosion | underwater: LIACi corrosion pool, out-of-fold | n/a | n/a | n/a | n/a | – | – | 0.087 | n/a | n/a | 0.37 / 0.62 | 381 |
| ostrava_unetpp_effb3 | semantic seg, corrosion | IN-AIR: industrial steel, Ostrava | 0.035 | 0.068 | 0.047 | 0.128 | – | – | – | 0.248 | 2.23 | 0.23 / 0.83 | 235 |
| vt_deeplabv3p_l2 | semantic seg, fair/poor/severe | IN-AIR: bridge steel, Virginia DOT | 0.086 | 0.158 | 0.109 | 0.287 | – | – | – | 0.276 | 5.44 | 0.21 / 0.93 | 426 |
| vt_yolo26m_seg | instance seg, fair/poor/severe | IN-AIR: bridge steel (VT data) | 0.077 | 0.143 | 0.093 | 0.309 | 0.012 | 0.004 | 0.015 | 0.238 | 0.27 | 0.30 / 0.38 | 57 |
| spiderbot_v3_yolo11s | box detector, corrosion | IN-AIR: Roboflow CorrosionLabNEO | n/a | n/a | n/a | n/a | – | – | 0.016 | n/a | n/a | 0.26 / 0.24 | 21 |

### Recall by corrosion size (expert instances found ≥ 50 %)

| model | small | medium | extensive |
|---|---|---|---|
| G1_ours | 0.10 (4/41) | 0.23 (13/56) | 0.25 (2/8) |
| uwnriqa_v8nseg_pre | 0.46 (19/41) | 0.57 (32/56) | 0.62 (5/8) |
| uwnriqa_v8nseg_scratch | 0.00 (0/41) | 0.00 (0/56) | 0.00 (0/8) |
| ostrava_unetpp_effb3 | 0.39 (16/41) | 0.16 (9/56) | 0.12 (1/8) |
| vt_deeplabv3p_l2 | 0.27 (11/41) | 0.27 (15/56) | 0.38 (3/8) |
| vt_yolo26m_seg | 0.29 (12/41) | 0.18 (10/56) | 0.38 (3/8) |

### Enhanced images (pixel IoU / box AP50; original → conservative → UVE-Net)

| model | pixel IoU | box AP50 |
|---|---|---|
| G1_ours | 0.105 → 0.069 → 0.104 | 0.091 → 0.048 → 0.089 |
| uwnriqa_v8nseg_pre | 0.339 → 0.324 → 0.266 | 0.539 → 0.377 → 0.466 |
| uwnriqa_v8nseg_scratch | 0.000 → 0.000 → 0.000 | 0.016 → 0.010 → 0.030 |
| uwnriqa_v10ndet_pre | n/a → n/a → n/a | 0.808 → 0.625 → 0.719 |
| yolo26_liaci_m_direct_oof | n/a → n/a → n/a | 0.087 → 0.050 → 0.050 |
| ostrava_unetpp_effb3 | 0.035 → 0.027 → 0.038 | – → – → – |
| vt_deeplabv3p_l2 | 0.086 → 0.059 → 0.071 | – → – → – |
| vt_yolo26m_seg | 0.077 → 0.020 → 0.032 | 0.015 → 0.013 → 0.014 |
| spiderbot_v3_yolo11s | n/a → n/a → n/a | 0.016 → 0.015 → 0.004 |

### Conditions (original images): pixel IoU (box AP50 for box-only detectors)

| model | camera_1280x720 (119) | camera_1920x1080 (89) | camera_640x480 (31) | dark (60) | low_contrast (60) | green_cast (52) | blue_cast (7) | with_paint_peel (115) | with_marine_growth (107) |
|---|---|---|---|---|---|---|---|---|---|
| G1_ours | 0.244 | 0.036 | 0.000 | 0.113 | 0.372 | 0.095 | 0.000 | 0.015 | 0.179 |
| uwnriqa_v8nseg_pre | 0.529 | 0.281 | 0.000 | 0.381 | 0.476 | 0.410 | 0.672 | 0.303 | 0.260 |
| uwnriqa_v8nseg_scratch | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| uwnriqa_v10ndet_pre | 0.875 | 0.755 | 0.505 | 0.880 | 0.729 | 0.885 | 0.838 | 0.741 | 0.815 |
| yolo26_liaci_m_direct_oof | 0.093 | 0.103 | 0.000 | 0.102 | 0.097 | 0.090 | 0.189 | 0.082 | 0.047 |
| ostrava_unetpp_effb3 | 0.046 | 0.031 | 0.000 | 0.079 | 0.017 | 0.006 | 0.067 | 0.040 | 0.014 |
| vt_deeplabv3p_l2 | 0.085 | 0.098 | 0.000 | 0.117 | 0.112 | 0.017 | 0.154 | 0.120 | 0.035 |
| vt_yolo26m_seg | 0.058 | 0.082 | 0.000 | 0.061 | 0.024 | 0.000 | 0.000 | 0.122 | 0.018 |
| spiderbot_v3_yolo11s | 0.005 | 0.041 | 0.000 | 0.011 | 0.035 | 0.003 | 0.146 | 0.036 | 0.002 |


### Grouped test split (evaluated once; thresholds chosen on validation)

| model | box AP50 | instance AP50 | pixel IoU | region recall | FP regions / image | box F1 @ val threshold (P / R) | leakage-free? |
|---|---|---|---|---|---|---|---|
| G1_ours | 0.040 | 0.035 | 0.028 | 0.052 | 0.10 | 0.018 (0.14 / 0.01), thr 0.35 | yes |
| yolo26_liaci_m_direct_oof | 0.148 | – | 0.046 | 0.299 | 0.26 | 0.254 (0.27 / 0.24), thr 0.2 | **no** (scene overlap) |
| wbf_G1_yolo26m | 0.152 | – | 0.058 | 0.559 | 0.59 | 0.274 (0.22 / 0.35), thr 0.05 | **no** (via YOLO26) |
| uwnriqa_v8nseg_pre | 0.498 | 0.487 | 0.360 | 0.531 | 0.06 | 0.515 (0.58 / 0.46), thr 0.25 | **no** (trained on 232/251) |
| uwnriqa_v10ndet_pre | 0.718 | – | 0.482 | 0.754 | 0.04 | 0.724 (0.78 / 0.67), thr 0.25 | **no** (trained on 232/251) |
| vt_deeplabv3p_l2 | – | – | 0.052 | 0.318 | 6.51 | – | yes (in-air) |
| ostrava_unetpp_effb3 | – | – | 0.025 | 0.104 | 1.51 | – | yes (in-air) |
| vt_yolo26m_seg | 0.004 | 0.002 | 0.035 | 0.531 | 0.41 | 0.007 (0.01 / 0.00), thr 0.25 | yes (in-air) |
| spiderbot_v3_yolo11s | 0.003 | – | 0.016 | 0.370 | 0.16 | 0.007 (0.02 / 0.00), thr 0.25 | yes (in-air) |

Ensemble (WBF of G1 and YOLO26-M boxes), decided on validation with a rule fixed beforehand (box AP50 ≥ best single + 0.01, image false positives ≤ 2 × G1): val box AP50 0.121 vs 0.091, rule passed; operating threshold 0.05 chosen by val box F1 (the lowest value of the grid). Because the YOLO26 validation images were themselves scene-leaked, **this does not demonstrate a leak-free improvement**; the ensemble is integrated as an experimental option only.

Visuals: `visuals/comparison_val.jpg` (10 images chosen from the expert labels only: 4 extensive, 4 small, 2 corrosion-free) and `visuals/failures_val.jpg` (each model's image with the most missed instances), also on the dashboard page *Corrosion models (external)*.

## 5. Findings

1. **Published numbers were reproduced** for every model whose authors released test data: VT DeepLabV3+ (88.2 % vs 86.67 % weighted F1), VT YOLO26m-seg (mask mAP50 0.197 vs 0.195), Ostrava UNet++ B3 (exact), uw_nriqa (0.495 vs 0.493), YOLO26 LIACi (0.1665, exact). Two Ostrava ResNet runs were not reproduced (pre-release split). SpiderBot could not be checked (its test set needs a Roboflow key).
2. **Headline metrics hide the corrosion class.** VT's 86.67 % is a background-weighted F1 (corrosion classes 0.24–0.65); uw_nriqa's 0.49 mAP50 averages 10 classes (corrosion alone 0.078).
3. **In-air models do not transfer to underwater hulls.** On grouped validation their pixel precision is 0.05–0.11, with 2–5 false-positive regions per image (VT DeepLabV3+ 5.4, Ostrava 2.2); box AP of the in-air YOLO models ≤ 0.016. They do find more *small* corrosion (Ostrava region recall 0.39 vs G1 0.10), but at a false-positive rate an inspector could not use.
4. **Every underwater external model has seen our evaluation scenes**, so none can be shown to beat G1 on LIACi without leakage. Their high LIACi scores fall sharply on images they did not train on.
5. **G1 stays the validated corrosion detector, and its weakness is confirmed**: grouped val box AP50 0.091, grouped test 0.040 (region recall 0.18 → 0.05); it does not generalise well to unseen scenes. Enhancement does not fix it (conservative 0.091 → 0.048, UVE-Net neutral).

## 6. Integration (step 6)

| Component | Status | How to use |
|---|---|---|
| G1 corrosion masks | **default**, validated leak-free | always on (`liaci_seg` role) |
| YOLO26-M LIACi second opinion, WBF with G1 at threshold 0.05 | **experimental**: improvement not demonstrable leak-free; most useful on footage outside LIACi | `uwinspect inspect-video ... --corrosion-ensemble` (env `yolo26_845` via `scripts/yolo26_infer.py`; box-only extra findings labelled "area from box") |
| VT DeepLabV3+ condition state (fair / poor / severe) inside detected corrosion | **experimental**, in-air model, not validated underwater | `--corrosion-states`; stored per finding (`cs_estimate`) and shown in the PDF next to the platform's own severity, never replacing it |

Both are in the model registry (`uwinspect models`), the database (`model_used`, `finding.source`, `finding.cs_estimate`), the PDF (models-used table, worklist notes) and the dashboard. Tested end to end on real ROV footage (inspection #5) and by `tests/test_corrosion_ext.py`. YOLO26 must run under Ultralytics 8.4.5: under our 8.4.220 only 9 / 48 confident boxes agree.

## 7. Recommendation (needs your decision)

Direct inference did not produce a better *validated* underwater corrosion detector. The evidence points to data, not architecture: LIACi has 218 training corrosion instances in a training split of 31 scene groups. Options, none started:
* **Fine-tune** an external underwater checkpoint (YOLO26-M LIACi, or uw_nriqa v8n-seg) on our grouped *train* split only, then compare on grouped val / test. Because we control the split, this removes their leakage. About 1 GPU-hour per model. **Needs your approval.**
* Use the in-air segmenters only as a high-recall *candidate generator* for human review of small corrosion (no training).
* Label corrosion on your own ROV footage: the only route to a test set outside LIACi.

## 8. Credits

Bianchi E., Hebdon M. (2022), corrosion condition-state dataset and trained DeepLabV3+ models, Virginia Tech, 10.7294/16624663 and 10.7294/16628668 (CC0), code beric7/corrosion_cs_classification (Apache-2.0) · Frič M. (2024), Corrosion in Industrial Complexes in Ostrava, Zenodo 11235637, models matejfric/corrosion-segmentation (DagsHub) · Bulnes Jiménez L. et al. (2026), Underwater Corrosion Detection with YOLO26, code Zenodo 23337632 (MIT), weights Zenodo 23338086 (CC BY-NC 4.0) · rukai2574, uw_nriqa segmentation benchmark weights (Apache-2.0) · TheShreyanshiDwivedi/corrosion-detection (YOLO26m-seg) · aziz-hizem/spiderbot-rust-detection (MIT) · Nash W., SpotRust (MIT) · Waszak M. et al., LIACi dataset (SINTEF, CC BY-NC-SA) · Ultralytics (AGPL-3.0).
