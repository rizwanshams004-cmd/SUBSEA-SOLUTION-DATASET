window.SUBSEA = {
 "numbers": {
  "lsui": {
   "conservative": {
    "psnr": 17.18,
    "ciede": 15.8,
    "ms": 22
   },
   "conservative_fusion": {
    "psnr": 18.58,
    "ciede": 14.69,
    "ms": 47
   },
   "original": {
    "psnr": 17.68,
    "ciede": 16.97,
    "ms": 5
   },
   "selective": {
    "psnr": 18.26,
    "ciede": 14.77,
    "ms": 64
   },
   "undive": {
    "psnr": 18.57,
    "ciede": 13.81,
    "ms": 562
   },
   "uvenet": {
    "psnr": 20.42,
    "ciede": 11.82,
    "ms": 142
   },
   "uvenet_s": {
    "psnr": 19.92,
    "ciede": 12.67,
    "ms": 20
   }
  },
  "lsui_pairs": 400,
  "models": {
   "original": 0.35,
   "conservative": 0.334,
   "selective": 0.344,
   "uvenet": 0.324
  },
  "n_models": 7,
  "findings": 916,
  "p1": 52,
  "test_images": 191
 },
 "findings": {
  "image": "image_0456.jpg",
  "n": 29,
  "top": [
   {
    "finding": "image_0456-08",
    "class": "paint_peel",
    "severity": "Moderate",
    "priority": "P2",
    "area_pct": 1.12
   },
   {
    "finding": "image_0456-11",
    "class": "paint_peel",
    "severity": "Light",
    "priority": "P3",
    "area_pct": 0.68
   },
   {
    "finding": "image_0456-26",
    "class": "paint_peel",
    "severity": "Light",
    "priority": "P3",
    "area_pct": 0.64
   },
   {
    "finding": "image_0456-03",
    "class": "paint_peel",
    "severity": "Light",
    "priority": "P3",
    "area_pct": 0.55
   },
   {
    "finding": "image_0456-13",
    "class": "paint_peel",
    "severity": "Light",
    "priority": "P3",
    "area_pct": 0.39
   }
  ]
 },
 "compare": [
  {
   "id": "1014",
   "psnr_in": 11.46,
   "psnr_out": 19.46
  },
  {
   "id": "1062",
   "psnr_in": 13.38,
   "psnr_out": 16.16
  },
  {
   "id": "111",
   "psnr_in": 16.09,
   "psnr_out": 26.56
  }
 ]
};
