"""Stage E paired-reference benchmark: every branch on the same fixed test images.

Output (DATA_ROOT/workspace/stage_e/<dataset>_test<n>/):
  per_image.csv   one row per (image, branch): all metrics + time
  summary.csv     per branch: mean, std, 95 % bootstrap CI of every metric
  summary.md      readable tables + statistics (Wilcoxon vs original, wins, oracle, correlations)
  examples/       input | reference | each branch, for the first images
  run.json        split file + fingerprint, branch versions/weights, leakage notes, software

Statistics, and why they are used:
  * bootstrap 95 % CI: tells whether a difference between branches is larger than noise
  * paired Wilcoxon signed-rank test vs 'original': same images, non-normal metric
    distributions, so a paired non-parametric test is appropriate
  * per-image wins + "oracle": how often each branch is the best for an image, and how
    good a PERFECT per-image selector would be. This is the upper bound for selective
    enhancement (Awad et al. 2026)
  * Spearman correlation of UCIQE/UIQM with reference metrics: do the no-reference
    scores agree with the reference? (The literature says often not.)
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..config import PipelineConfig
from ..enhance import checks as chk
from ..enhance.branches import all_branches
from ..paths import WORKSPACE
from ..provenance import software_versions, utc_now, write_json
from ..quality.uw_metrics import uciqe, uiqm
from .datasets import DATASETS, split_fingerprint, test_split, val_split
from .metrics import all_reference_metrics

METRICS = ["psnr", "ssim", "lpips", "ciede2000", "uciqe", "uiqm",
           "structure_vs_input", "edge_recall_vs_input", "new_clipping", "ms"]
HIGHER_IS_BETTER = {"psnr": True, "ssim": True, "lpips": False, "ciede2000": False}


def _label(img, text, width=256):
    h, w = img.shape[:2]
    t = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    bar = np.full((22, width, 3), 30, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def evaluate_paired(dataset: str = "lsui", n: int = 400, seed: int = 0,
                    branch_names: list[str] | None = None, cfg: PipelineConfig | None = None,
                    n_examples: int = 12, progress: Callable[[str], None] = print, split: str = "test") -> dict:
    cfg = cfg or PipelineConfig()
    ds = DATASETS[dataset]
    names = test_split(ds, n, seed) if split == "test" else val_split(ds, n, seed=1, test_n=n, test_seed=seed)
    from ..enhance.selector import SelectiveBranch
    pool = all_branches(cfg.enhance)
    pool.append(SelectiveBranch(cfg.enhance, cfg, pool))  # the approach's per-image selection rule
    branches = [b for b in pool if not branch_names or b.name in branch_names]
    avail = {b.name: b.available() for b in branches}
    branches = [b for b in branches if avail[b.name][0]]
    decisions = []
    out_root = WORKSPACE / "stage_e" / f"{dataset}_{split}{len(names)}"
    (out_root / "examples").mkdir(parents=True, exist_ok=True)
    started = utc_now()
    progress(f"{dataset}: {len(names)} pairs, branches {[b.name for b in branches]}")

    rows = []
    for k, name in enumerate(names):
        inp = cv2.imread(str(ds.input_dir / name))
        ref = cv2.imread(str(ds.ref_dir / name))
        resized_ref = ref.shape != inp.shape
        if resized_ref:
            ref = cv2.resize(ref, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_AREA)
        tiles = [_label(inp, "input"), _label(ref, "reference")]
        for br in branches:
            t0 = time.perf_counter()
            out = br.enhance_image(inp)
            ms = (time.perf_counter() - t0) * 1000
            m = all_reference_metrics(ref, out)
            m.update(uciqe=uciqe(out)["uciqe"], uiqm=uiqm(out)["uiqm"],
                     structure_vs_input=chk.structure_similarity(inp, out),
                     edge_recall_vs_input=chk.edge_stats(inp, out)["edge_recall"],
                     new_clipping=max(0.0, chk.clipped_fraction(out) - chk.clipped_fraction(inp)), ms=ms)
            rows.append({"image": name, "branch": br.name, "trained_on_this_dataset": br.name in ds.trained_on_by,
                         "ref_resized": resized_ref, **m})
            if br.name == "selective":
                d = br.last_decision
                decisions.append({"image": name, "condition": d["condition"], "hint": d["hint"],
                                  "selected": d["selected"], "trace": " | ".join(d["trace"])})
            if k < n_examples:
                tiles.append(_label(out, f"{br.name}  PSNR {m['psnr']:.1f}  dE {m['ciede2000']:.1f}"))
        if k < n_examples:
            hmax = max(t.shape[0] for t in tiles)
            grid = np.hstack([np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0))) for t in tiles])
            cv2.imwrite(str(out_root / "examples" / f"{Path(name).stem}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (k + 1) % 25 == 0:
            progress(f"  {k + 1}/{len(names)} images")

    with open(out_root / "per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if decisions:
        with open(out_root / "selective_decisions.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(decisions[0].keys()))
            w.writeheader()
            w.writerows(decisions)
    summary = summarize(rows, [b.name for b in branches])
    if decisions:
        from collections import Counter
        summary["selective_choices"] = dict(Counter(d["selected"] for d in decisions))
        summary["selective_conditions"] = dict(Counter(d["condition"] for d in decisions))
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["branch", "metric", "mean", "std", "ci95_low", "ci95_high"])
        for b, ms_ in summary["per_branch"].items():
            for metric, s in ms_.items():
                w.writerow([b, metric, s["mean"], s["std"], s["ci95"][0], s["ci95"][1]])
    (out_root / "summary.md").write_text(render_markdown(dataset, ds, names, summary), encoding="utf-8")
    write_json(out_root / "run.json", {
        "dataset": dataset, "n_images": len(names), "seed": seed,
        "split": split,
        "split_file": (f"configs/splits/{dataset}_test_{n}_seed{seed}.txt" if split == "test"
                       else f"configs/splits/{dataset}_val_{n}_seed1.txt"),
        "split_fingerprint": split_fingerprint(names),
        "branches": {b.name: b.describe() for b in branches},
        "unavailable": {k: v[1] for k, v in avail.items() if not v[0]},
        "leakage": {b.name: b.name in ds.trained_on_by for b in branches},
        "reference_note": "references are preferred outputs of earlier methods, not ground truth",
        "started_utc": started, "finished_utc": utc_now(), "software": software_versions(),
        "config": cfg.to_dict(),
    })
    progress(f"done -> {out_root}")
    return {"out": str(out_root), "summary": summary}


def _bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict], branches: list[str]) -> dict:
    from scipy.stats import spearmanr, wilcoxon
    images = sorted({r["image"] for r in rows})
    table = {(r["image"], r["branch"]): r for r in rows}
    per_branch = {}
    for b in branches:
        per_branch[b] = {}
        for m in METRICS:
            x = np.array([table[(i, b)][m] for i in images], float)
            x = x[np.isfinite(x)]
            per_branch[b][m] = {"mean": float(x.mean()), "std": float(x.std()), "ci95": _bootstrap_ci(x)}
    tests = {}
    if "original" in branches:
        for b in branches:
            if b == "original":
                continue
            tests[b] = {}
            for m in HIGHER_IS_BETTER:
                a = np.array([table[(i, b)][m] for i in images])
                o = np.array([table[(i, "original")][m] for i in images])
                ok = np.isfinite(a) & np.isfinite(o)
                stat = wilcoxon(a[ok], o[ok])
                better = (a[ok] > o[ok]) if HIGHER_IS_BETTER[m] else (a[ok] < o[ok])
                tests[b][m] = {"p_value": float(stat.pvalue), "share_images_better": float(better.mean())}
    wins, oracle = {}, {}
    for m, hib in HIGHER_IS_BETTER.items():
        best = []
        for i in images:
            vals = {b: table[(i, b)][m] for b in branches}
            pick = max(vals, key=vals.get) if hib else min(vals, key=vals.get)
            best.append((pick, vals[pick]))
        wins[m] = {b: sum(p == b for p, _ in best) for b in branches}
        oracle[m] = float(np.mean([v for _, v in best if np.isfinite(v)]))
    corr = {}
    for nr in ("uciqe", "uiqm"):
        for m in HIGHER_IS_BETTER:
            x = [r[nr] for r in rows]
            y = [r[m] for r in rows]
            rho = spearmanr(x, y)
            corr[f"{nr}~{m}"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    return {"per_branch": per_branch, "wilcoxon_vs_original": tests, "wins": wins,
            "oracle": oracle, "spearman": corr, "n_images": len(images)}


def render_markdown(dataset, ds, names, s) -> str:
    branches = list(s["per_branch"])
    fmt = lambda b, m, nd=3: f"{s['per_branch'][b][m]['mean']:.{nd}f}"  # noqa: E731
    lines = [f"# Stage E paired benchmark: {dataset.upper()} ({s['n_images']} test images)", "",
             "References are *preferred outputs of earlier enhancement methods*, not ground truth.",
             f"Branches trained on this dataset (scores not fair): {', '.join(ds.trained_on_by) or 'none'}.", "",
             "| branch | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CIEDE2000 ↓ | UCIQE | UIQM | structure vs input | edge recall vs input | new clipping | ms/img |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in branches:
        lines.append(f"| {b} | {fmt(b,'psnr',2)} | {fmt(b,'ssim')} | {fmt(b,'lpips')} | {fmt(b,'ciede2000',2)} | "
                     f"{fmt(b,'uciqe')} | {fmt(b,'uiqm',2)} | {fmt(b,'structure_vs_input')} | "
                     f"{fmt(b,'edge_recall_vs_input')} | {fmt(b,'new_clipping',4)} | {fmt(b,'ms',0)} |")
    lines += ["", "95 % bootstrap confidence intervals are in `summary.csv`.", "",
              "## Paired Wilcoxon test vs original (share of images where the branch is better)", "",
              "| branch | PSNR | SSIM | LPIPS | CIEDE2000 |", "|---|---|---|---|---|"]
    for b, t in s["wilcoxon_vs_original"].items():
        lines.append(f"| {b} | " + " | ".join(
            f"{t[m]['share_images_better']*100:.0f} % (p={t[m]['p_value']:.1e})" for m in HIGHER_IS_BETTER) + " |")
    lines += ["", "## Best branch per image (wins) and perfect per-image selector (oracle)", "",
              "| metric | " + " | ".join(branches) + " | oracle mean |", "|---|" + "---|" * (len(branches) + 1)]
    for m, w in s["wins"].items():
        lines.append(f"| {m} | " + " | ".join(str(w[b]) for b in branches) + f" | {s['oracle'][m]:.3f} |")
    lines += ["", "## Do no-reference scores agree with the reference? (Spearman ρ over all outputs)", "",
              "| pair | ρ | p |", "|---|---|---|"]
    for k, v in s["spearman"].items():
        lines.append(f"| {k} | {v['rho']:.2f} | {v['p']:.1e} |")
    lines += ["", "For LPIPS and CIEDE2000 lower is better, so a *negative* ρ means agreement."]
    if "selective_choices" in s:
        lines += ["", "## Selective rule: what it chose", "",
                  f"Conditions: {s['selective_conditions']}  ",
                  f"Selected branch: {s['selective_choices']}"]
    return "\n".join(lines) + "\n"
