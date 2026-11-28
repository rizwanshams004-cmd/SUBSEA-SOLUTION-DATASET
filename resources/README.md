# Resources

Everything this project is built on: research papers, datasets, tools and project
documents. Numbers [n] match the approach report
(`project_documents/Underwater_ROV_Image_Processing_Approach.docx`).

**PDF policy.** Only openly licensed PDFs are stored here (CVF Open Access,
ECVA Open Access, Creative Commons). Publisher-licensed PDFs (IEEE, Elsevier) carry
"Authorized licensed use limited to: Air University" and are **not** redistributed;
use the DOI link through the university library.

## Papers

| # | Paper | File / link | Used in the project for |
|---|---|---|---|
| 1 | Akkaynak & Treibitz, *A Revised Underwater Image Formation Model*, CVPR 2018 | [PDF](papers/01_Akkaynak2018_Revised_Underwater_Image_Formation_Model_CVPR.pdf) | Physics chapter: two different coefficients (direct signal vs backscatter); why fog-removal models fail underwater |
| 2 | Akkaynak & Treibitz, *Sea-thru*, CVPR 2019 | [PDF](papers/02_Akkaynak2019_SeaThru_CVPR.pdf) | Range-based backscatter estimation (the basis of UnDIVE's backscatter removal); future branch when depth is available |
| 3 | Ancuti et al., *Enhancing Underwater Images and Videos by Fusion*, CVPR 2012 | IEEE: [10.1109/CVPR.2012.6247661](https://doi.org/10.1109/CVPR.2012.6247661) | `conservative_fusion` branch: two inputs, four weight maps, Laplacian-pyramid blending |
| 4 | Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond (UIEB, Water-Net)*, TIP 2020 | IEEE: [10.1109/TIP.2019.2955241](https://doi.org/10.1109/TIP.2019.2955241) | UIEB paired benchmark in Stage E; shows that UCIQE/UIQM winners can look worse |
| 5 | Li et al., *Ucolor*, TIP 2021 | IEEE: [10.1109/TIP.2021.3076367](https://doi.org/10.1109/TIP.2021.3076367) | Candidate 2 (official code needs TensorFlow 1.6 and could not be run); CIEDE2000 colour-checker protocol |
| 6 | Xie et al., *UVEB / UVE-Net*, CVPR 2024 | [PDF](papers/06_Xie2024_UVEB_UVE-Net_CVPR.pdf) | Candidate 3: video model with official weights (large and small) |
| 7 | Srinath et al., *UnDIVE*, WACV 2025 | [PDF](papers/07_Srinath2025_UnDIVE_WACV.pdf) | Candidate 4: generative prior + physics + temporal loss, official weights |
| 8 | Zhai et al., *Image Enhancement: A Necessity for Effective Underwater Object Detection?*, EAAI 2026 | Elsevier: [10.1016/j.engappai.2026.115599](https://doi.org/10.1016/j.engappai.2026.115599) | Evidence that enhancement can reduce detection, especially for small objects |
| 9 | Awad et al., *Revisiting Underwater Image Enhancement for Object Detection*, J. Imaging 2026 (CC BY, 80 MB) | MDPI open access: [10.3390/jimaging12010018](https://doi.org/10.3390/jimaging12010018) · code [RSSL-MTU/Enhancement-Detection-Analysis](https://github.com/RSSL-MTU/Enhancement-Detection-Analysis) | Per-image evaluation; selective enhancement beats always-enhance; quality scores ≠ detection |
| 10 | Saleem et al., *Enhancement as Augmentation*, WACVW 2026 | [PDF](papers/10_Saleem2026_Enhancement_as_Augmentation_WACVW.pdf) | Detector training protocol: original vs enhanced vs mixed-domain training, test on originals |
| 11 | Yang & Sowmya, *UCIQE*, TIP 2015 | IEEE: [10.1109/TIP.2015.2491020](https://doi.org/10.1109/TIP.2015.2491020) | No-reference metric (coefficients 0.4680 / 0.2745 / 0.2576, verified) |
| 12 | Panetta et al., *UIQM*, JOE 2016 | IEEE: [10.1109/JOE.2015.2469915](https://doi.org/10.1109/JOE.2015.2469915) | No-reference metric (0.0282 / 0.2953 / 3.5753, verified); its sharpness part is unreliable on smooth surfaces (our finding) |
| 13 | Teed & Deng, *RAFT*, ECCV 2020 | [PDF](papers/13_Teed2020_RAFT_Optical_Flow_ECCV.pdf) | Stage E temporal test: motion-aligned flicker / warping error |
| 14 | Pertuz et al., *Analysis of Focus Measure Operators*, Pattern Recognition 2013 | Elsevier: [10.1016/j.patcog.2012.11.011](https://doi.org/10.1016/j.patcog.2012.11.011) | Stage B focus: LAPV + Tenengrad, judged relative to the clip |
| 15 | Waszak et al., *LIACi: Semantic Segmentation in Underwater Ship Inspections*, JOE 2023 (CC BY 4.0) | [PDF](papers/15_Waszak2023_LIACi_Ship_Inspection_Dataset_JOE_CC-BY.pdf) · data: https://liaci.sintef.cloud (non-commercial) | Underwater defect classes: corrosion, paint peel, marine growth |

### Other methods used in the code
| Method | Reference | Where |
|---|---|---|
| Immerkær noise estimate | J. Immerkær, *Fast Noise Variance Estimation*, CVIU 64(2), 1996 | Stage B noise |
| Dark channel prior / underwater DCP | He et al., CVPR 2009 / TPAMI 2011; Drews et al., ICCV Workshops 2013 | Stage B haze proxy |
| SSIM | Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*, TIP 2004 | Cut detection, safety checks, Stage E |
| Farnebäck optical flow | G. Farnebäck, SCIA 2003 | Stage B motion |
| Grey-world white balance | G. Buchsbaum, J. Franklin Inst. 1980 | Conservative branch |
| Bilateral filter | Tomasi & Manduchi, ICCV 1998 | Conservative branch |
| CLAHE | K. Zuiderveld, *Graphics Gems IV*, 1994 | Conservative branch |
| Frequency-tuned saliency | Achanta et al., CVPR 2009 | Fusion weight map |
| SlowTV / KBR depth | Spencer et al., *Kick Back & Relax*, ICCV 2023 | Depth for UnDIVE's backscatter removal |
| LPIPS | Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018 | Stage E perceptual distance |
| CIEDE2000 | Sharma et al., *Color Research & Application* 30(1), 2005 | Stage E colour error |

## Datasets
| Dataset | Type | Where | Licence / notes |
|---|---|---|---|
| LSUI | paired underwater images | `../datasets/underwater_enhancement/lsui_dataset` | academic |
| UIEB | paired underwater images (890 + 60 challenging) | `project/scripts/download_datasets.py uieb` | academic, official Google Drive links |
| Corrosion / rust sets (5) | detection (YOLO format), mostly in-air | `../datasets/corrosion`, `../datasets/rust` | see `../datasets/README.md` |
| LIACi | underwater ship-inspection masks | https://liaci.sintef.cloud | non-commercial; access form on the website |
| UVEB | paired underwater video | Baidu / Terabox links in github.com/yzbouc/UVEB | needs manual download (app login) |
| UVE-38K | paired underwater video | github.com/TrentQiQ/UVE-38K | Part I on Google Drive; full set on request. **UnDIVE was trained on it**, so it cannot be used to test UnDIVE fairly |

## Software and models
See `project/docs/THIRD_PARTY.md` for the exact commits, weight hashes and licences
of UVE-Net, UnDIVE and SlowTV. Tools: FFmpeg, OpenCV, PyTorch, Ultralytics YOLO (AGPL-3.0).
