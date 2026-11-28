# How the pipeline works: plain-language guide

This guide explains every part of the system in simple words: what it does, why it
is needed, and what it cannot do. Paper references match your approach report.

---

## The big idea
The video is treated like **evidence in an investigation**:
1. Keep the original safe and never change it.
2. Measure how good or bad each part of the video is.
3. Try several careful ways to make it clearer.
4. **Check** that no method damaged or invented anything.
5. Keep the safest version. If nothing is safe, keep the original.

```
video ──► Stage A ──► Stage B ──► Stage C ──► (Stage D, E, F later)
          protect      measure     enhance + check + choose
```

---

## Stage A: protect the evidence  (`stage_a_ingest.py`)

| What it does | Why |
|---|---|
| Copies the video into `original/` and makes it **read-only** | Nothing can overwrite the evidence by accident |
| Computes a **SHA-256 hash** (a digital fingerprint) | If even one byte changes, the fingerprint changes. `uwinspect verify` proves the file is untouched |
| Reads the metadata with **ffprobe** (codec, size, frame rate, colour format, extra streams) | We must know exactly what the camera recorded |
| Lists **every frame with its timestamp** (`frame_index.csv`) | Any result can be traced back to "frame 1234 at 41.13 s" |
| Checks: frame count matches, duration matches, no dropped frames | Catches broken or incomplete recordings early |
| Writes a **manifest** (`processing.json`) | A diary of every step: settings, software versions, output fingerprints, checks passed |

**Why FFmpeg, not OpenCV, for reading?** OpenCV can skip or repeat frames and gives
unreliable timestamps for some files. FFmpeg gives exact frames and exact times.

---

## Stage B: measure the video  (`stage_b_quality.py`, `quality/`)

Every frame gets a "health check". Measurements are taken on a smaller copy
(960 px wide) so different cameras give comparable numbers. Exported images keep
full resolution.

| Measurement | Simple meaning | Method |
|---|---|---|
| **Focus** | Is it sharp? | Laplacian variance and Tenengrad: they measure how strong the edges are. Blur is judged **relative to the rest of the clip**, because a sandy seabed is naturally less "edgy" than a rusty pipe (Pertuz 2013). Both measures must agree |
| **Noise** | Is it grainy? | Immerkær 1996: a small filter that responds to grain but not to smooth areas |
| **Exposure / clipping** | Too dark? Burnt white? | Brightness statistics; pixels at 0 or 255 have lost detail forever |
| **Colour cast** | How green/blue/yellow is it? | Average colour in CIELab (a colour space where distance ≈ human-perceived difference) |
| **Contrast** | Is it flat and grey? | Spread of brightness values |
| **Haze** | Is there a "milky veil"? | Dark channel (He 2009, underwater version Drews 2013): haze lifts the darkest pixels. **Also requires low contrast** (see the fixes list below) |
| **UCIQE, UIQM** | Underwater quality scores | Supporting only, never the decision (papers 8–12 show they can be wrong) |
| **Similarity / duplicates** | Is this frame the same as the last? | SSIM. Duplicates are **marked, never deleted** |
| **Motion** | Is the camera moving? Is something moving (bubbles, plume)? | Optical flow (Farnebäck): global = camera, residual = moving things |

### Clips
The video is cut into short clips so each clip has **one scene and one water condition**:
* **Hard cut:** the colour histogram jumps AND the image structure changes.
  The structure check stops a light switching on from looking like a new scene.
* **Colour drift:** the water colour slowly changes too much.
* **Max length:** 10 s, so video models get manageable pieces.
* Each clip keeps **4 extra frames at each end** (context) for video models.

Each clip gets a **condition** (clear / moderate / strong degradation / poor capture)
and a **hint** (which branch to try first). The hint is a hypothesis; Stage E must prove it.

**Keyframes:** the sharpest good frame in each third of the clip, saved as PNG (lossless).

---

## Stage C: enhance, check, choose  (`stage_c_enhance.py`, `enhance/`)

### The branches (candidates)
| Branch | What it is |
|---|---|
| `original` | The unchanged frame. **A valid answer, not a failure**: enhancement is not always better |
| `conservative` | Three careful steps (below) |
| `conservative_fusion` | Ancuti 2012 fusion of two versions of the frame (below) |
| `uvenet` | **UVE-Net** (CVPR 2024), the official network and weights. A *video* model: it looks at the previous, current and next frame (a sliding window; at the clip edges the missing neighbour is mirrored). It turns the middle frame into filters and applies them to all three frames, so neighbouring frames help each other. Runs on the GPU |
| `uvenet_s` | The official small UVE-Net: about 9× faster, similar results |
| `undive` | **UnDIVE** (WACV 2025), the official pipeline: (1) **SlowTV** estimates depth for every frame; (2) the official backscatter removal fits the water's "veil" (Sea-Thru idea: the haze gets stronger with distance) and subtracts it; (3) the official network, which uses features learned by a diffusion model, corrects the lighting. Runs on the GPU and CPU |
| `ucolor` | Not run: its official code needs 2018-era TensorFlow 1.6 + MATLAB. The report states this |

### The conservative branch, step by step
**Step 1: colour correction (grey world).**
* *Idea:* on average a scene should be roughly grey. If it is green on average, the
  water added green, so reduce green and boost red until the average is grey.
* *Careful parts:*
  * done in **linear light** (real light amounts, not the camera's gamma curve)
  * brightness kept the same, only colour changes
  * **gains capped at 2×**: a red channel that is almost empty would only give amplified noise
  * gains **smoothed over time** (1 s), so colours never jump between frames
* *Weakness (seen in the demo):* if the scene really is mostly one colour (orange
  pipes), grey world over-corrects a little towards blue. The cap limits this.

**Step 2: edge-preserving denoise (bilateral filter).**
* *Idea:* average each pixel with neighbours that look similar, but not across an edge,
  so grain is reduced and cracks stay.
* Runs **only if Stage B measured noise above the limit** (on the demo, noise was low, so it was skipped).

**Step 3: CLAHE on brightness only.**
* *Idea:* stretch contrast **locally** (in 8×8 tiles), with a limit so noise is not blown up.
* *Careful parts:*
  * only brightness changes; every pixel's R, G and B are scaled by the same factor, so **colour stays exactly the same**
  * a soft "shoulder" stops bright areas from burning to white
* *Weakness:* in flat areas (open water) it can bring out grain.

### The fusion branch (Ancuti et al. 2012)
1. **Input 1** = the colour-corrected frame (good colours).
2. **Input 2** = input 1 after denoise and CLAHE (good contrast).
3. For every pixel, four **weight maps** decide how much to take from each input:
   * edges (Laplacian)
   * local contrast
   * saliency (what stands out to the eye)
   * exposedness (is it well lit, neither too dark nor too bright)
4. The two inputs are blended with **image pyramids** (blending at several sizes),
   so there are no visible seams.

Result: usually gentler than `conservative`.

### The safety checks (`enhance/checks.py`)
| Check | Question it answers | Limit |
|---|---|---|
| **structure** | Is the texture still the same texture? It ignores brightness/contrast changes, which are the point of enhancement | ≥ 0.80 |
| **edge recall** | Are the original edges (cracks, boundaries) still there? | ≥ 0.80 |
| **new clipping** | Did we burn detail to pure black/white? | ≤ 1 % |
| **extra flicker** | Does the enhanced video jump in brightness/colour where the original did not? | ≤ 0.5 |
| new edges | How many new edges appeared? It may be revealed detail OR amplified noise | reported only |
| UCIQE / UIQM | Classic scores | reported only |

### Choosing
* Follow the Stage B hint.
* Take the **first branch that passes every check**.
* Otherwise fall back step by step down to `original`, and flag for human review.
* Every decision is written as a "trace", e.g.
  `conservative: rejected (new clipping 0.27 > 0.01) → conservative_fusion: accepted`.

---

## Stage E: prove it on real data  (`stage_e/`)

Stage C's checks only ask "did the method damage anything?". Stage E asks
"how good is it, measured against something?".

**Paired datasets** contain a raw underwater image plus a *reference* image:
* **LSUI**: about 4,200 pairs, already in this repository
* **UIEB**: 890 pairs, downloaded by `scripts/download_datasets.py`

⚠️ The reference is **not** the true colour of the scene. It is the output of an older
enhancement method that people liked best. So "close to the reference" means
"close to what people preferred", not "physically correct".

⚠️ **Leakage.** A model must not be tested on images it learned from. UnDIVE was trained
on UIEB, so its UIEB scores are unfair. LSUI was used by none of the models, so it is
the clean test.

| Metric | Simple meaning | Better |
|---|---|---|
| PSNR | how close the pixel values are | higher |
| SSIM | how close the structure (edges, textures) is | higher |
| LPIPS | how different it *looks* to people (a neural-network measure) | lower |
| CIEDE2000 | colour difference (~1 just noticeable, 5–10 clearly different) | lower |
| structure / edge recall vs input | did enhancement keep the input's texture and edges? | higher |

**Statistics**, so the results stand up in a defense:
* **95 % confidence interval:** if two branches' intervals overlap a lot, the difference may be luck.
* **Paired Wilcoxon test vs original:** on the same images, is the branch better more often than chance? (p < 0.05)
* **Wins + oracle:** which branch is best per image, and how good a *perfect* chooser would be.
  This is the ceiling for the "selective enhancement" idea.
* **Spearman correlation of UCIQE/UIQM with the reference metrics:** do the "no-reference"
  scores agree with reality?

The test images are a **fixed list** saved in `configs/splits/`, so everyone tests the same images.

## Phase 7: does enhancement help find defects?  (`detection/`)

Dataset: **LIACi**. 1,893 real underwater ship-inspection images with expert outlines
(polygons) of corrosion, paint peel, marine growth, generic defects and 6 ship parts.
The authors' own train/test split is used.

The detector is **YOLO11 instance segmentation**: it outlines each defect at the pixel level.

Four ways of training, exactly as in papers [9] and [10]:
| Regime | Train on | Idea |
|---|---|---|
| R1 original | original images | baseline |
| R2 enhanced | enhanced images (and tested on enhanced) | "always enhance" |
| R3 mixed | original + enhanced | "enhancement as augmentation" (Saleem 2026) |
| R4 control | original twice | checks that R3's gain is not just from twice the training |

Every model is tested on the original **and** the enhanced test images. The main number is
**mask mAP50-95**: how well the predicted outlines overlap the expert outlines, averaged over
strict and loose overlap thresholds (0 = useless, 1 = perfect).

## Things the tests caught and I fixed (good material for your defense)
1. **UIQM's sharpness part fails on smooth surfaces.** Focus therefore uses other measures.
2. **The haze measure called a clean grey plate "hazy".** It now also needs low contrast.
3. **A real scene cut was missed** on hazy footage: two different scenes had SSIM 0.605.
   The fix uses only SSIM's structure part.
4. **SSIM's structure part says "identical" for any two flat areas**, because a
   small constant dominates. It now scores only textured areas.
5. **A 40 % dimming looked like a scene cut** after fix 4. Only clearly textured areas count now.
6. **OpenCV 16-bit CLAHE silently removes the contrast limit.** It now uses 8-bit CLAHE as defined.
7. **Changing brightness in Lab clipped 30 % of the red channel** on a deep-blue scene.
   It now scales R, G and B together, which keeps the colour exactly.
8. **Bright areas burnt to white** (6 %). A soft highlight shoulder fixed it.
9. **UCIQE scored the hazy green original higher than the clear corrected image**
   (0.302 vs 0.213), because it rewards colourfulness, and the cast *is* colour. This is
   proof that metrics cannot be the judge.

---

## Where to see the results
```
workspace/insp_demo/report/stage_c_report.html   ← open this (one self-contained file)
workspace/insp_demo/clips/clip_000N/
    steps_f*.jpg      what each step does to one frame
    comparison.jpg    all branches side by side, green border = selected
    gains.png         colour gains over time (thin = per frame, thick = smoothed)
    preview.mp4       side-by-side video (watch for flicker)
    selection.json    the decision and its reasons
    <branch>/clip.mkv the full enhanced clip (lossless)
    <branch>/branch.json  all numbers for that branch
```

## How to run on your own video
```powershell
D:\FYP\.venv\Scripts\uwinspect.exe run D:\path\dive.mp4 --workspace D:\FYP\workspace --id my_dive
D:\FYP\.venv\Scripts\uwinspect.exe enhance D:\FYP\workspace\my_dive
```

## What is NOT done yet (honest list)
* **UVE-Net and UnDIVE now run with their official weights** (see `docs/RESULTS_stage_c_demo.md`).
  **Ucolor does not run** (TensorFlow 1.6 stack). UnDIVE failed the safety checks on the
  demo because its official backscatter step clips about 12 % of pixels and flickers.
* **Your `final_model.pth`** waits for its training code (see `models/README.md`).
* **All thresholds are first guesses.** They must be calibrated on real ROV footage
  or UVEB in Stage E.
* **The demo video is made from still photos with fake camera motion.** It is good for
  seeing what the methods do, not for final conclusions.
* **The temporal check here is simple** (average brightness/colour). Stage E adds RAFT
  optical-flow alignment and the full structure and detection tests.
