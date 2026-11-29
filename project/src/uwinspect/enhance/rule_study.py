"""Redesigning the selective enhancement rule on VALIDATION data, then testing it once.

    uwinspect rule-study            (CPU, minutes; needs stage_e/lsui_val400, lsui_test400, uieb_test400)

Why this can run without the GPU: every enhancement branch is deterministic, and the paired benchmark
already stores, per image and branch, the reference metrics AND the safety-check values (structure, edge
recall, new clipping). A selection rule only picks one branch per image, so its result on a split is exactly
the row of the branch it picks. Candidate rules are therefore replayed on those tables.

Candidate rules (all keep the same safety checks; a rejected branch falls through to the next):
  V0 current       production table (condition -> ordered list), selective rule v1 (frozen as V0_TABLE)
  V1 uvenet        always UVE-Net                       V2 uvenet_s   always UVE-Net-s (7x faster)
  V3 fusion        always conservative fusion
  V4 reordered     'moderate' images go to UVE-Net-s first instead of the weak conservative branch
  V5 reordered+    as V4, and 'already clear' images are also enhanced with UVE-Net-s
  V6 learned       a small decision tree predicts, from no-reference features of the ORIGINAL image only
                   (condition, UCIQE, UIQM), the branch with the best per-image score; trained on the
                   validation split; validation score is 5-fold cross-validated (no image scores itself)
Pre-registered choice (fixed before seeing validation results):
  1. drop rules whose mean new clipping on validation is > 0.005 (visible artefacts);
  2. score = mean rank over PSNR (high), SSIM (high), LPIPS (low), CIEDE2000 (low) on validation;
  3. best score wins; a tie (difference < 0.25 rank) goes to the faster rule.
The chosen rule is then reported ONCE on the LSUI test 400 and UIEB test 400 (UIEB references are earlier
methods' outputs, and UnDIVE was trained on UIEB: noted in the report). Temporal flicker per rule is
estimated from the branches' measured flicker on the 5 real videos, weighted by how often each is chosen.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import WORKSPACE

E = WORKSPACE / "stage_e"
METRICS = {"psnr": 1, "ssim": 1, "lpips": -1, "ciede2000": -1}     # +1 higher is better
V0_TABLE = {   # selective rule v1 (before 30 Nov 2026), frozen here so V0 keeps its meaning
    "original": ["original"],
    "conservative": ["conservative", "conservative_fusion", "original"],
    "uvenet": ["uvenet", "uvenet_s", "undive", "conservative_fusion", "conservative", "original"],
    "original+human_review": ["original"],
}
ORDERS = {
    "V0_current": V0_TABLE,
    "V4_reordered": {**V0_TABLE, "conservative": ["uvenet_s", "conservative_fusion", "conservative", "original"]},
    "V5_reordered_plus": {**V0_TABLE, "conservative": ["uvenet_s", "conservative_fusion", "conservative", "original"],
                          "original": ["uvenet_s", "original"]},
}
FIXED = {"V1_uvenet": "uvenet", "V2_uvenet_s": "uvenet_s", "V3_fusion": "conservative_fusion"}
MAX_CLIP = 0.005


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = E / name
    pi = pd.read_csv(d / "per_image.csv")
    dec = pd.read_csv(d / "selective_decisions.csv")
    return pi, dec


def _safe(row, safety) -> bool:
    return (row.structure_vs_input >= safety.min_structure and row.edge_recall_vs_input >= safety.min_edge_recall
            and row.new_clipping <= safety.max_new_clipping)


def choose_by_order(pi: pd.DataFrame, dec: pd.DataFrame, order: dict, safety) -> pd.Series:
    tab = {(r.image, r.branch): r for r in pi.itertuples()}
    out = {}
    for r in dec.itertuples():
        pick = "original"
        for b in order[r.hint]:
            if b == "original":
                break
            row = tab.get((r.image, b))
            if row is not None and _safe(row, safety):
                pick = b
                break
        out[r.image] = pick
    return pd.Series(out)


def features(pi: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    o = pi[pi.branch == "original"].set_index("image")[["uciqe", "uiqm"]]
    c = pd.get_dummies(dec.set_index("image")["condition"]).astype(float)
    return o.join(c, how="inner").fillna(0)


def best_branch(pi: pd.DataFrame, branches: list[str]) -> pd.Series:
    """Per image, the branch with the best mean rank over the four reference metrics."""
    sub = pi[pi.branch.isin(branches)].copy()
    for m, s in METRICS.items():
        sub[f"r_{m}"] = sub.groupby("image")[m].rank(ascending=s < 0)
    sub["r"] = sub[[f"r_{m}" for m in METRICS]].mean(axis=1)
    return sub.loc[sub.groupby("image")["r"].idxmin()].set_index("image")["branch"]


def learned(train_pi, train_dec, test_pi, test_dec, branches, safety, seed=0):
    from sklearn.tree import DecisionTreeClassifier
    Xtr, ytr = features(train_pi, train_dec), best_branch(train_pi, branches)
    Xtr = Xtr.loc[ytr.index]
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=seed).fit(Xtr, ytr)
    Xte = features(test_pi, test_dec).reindex(columns=Xtr.columns, fill_value=0)
    pred = pd.Series(clf.predict(Xte), index=Xte.index)
    tab = {(r.image, r.branch): r for r in test_pi.itertuples()}
    return pred.map(lambda b: b).where([_safe(tab[(i, b)], safety) for i, b in pred.items()], "original"), clf


def score(pi: pd.DataFrame, choice: pd.Series) -> dict:
    tab = pi.set_index(["image", "branch"])
    rows = tab.loc[list(zip(choice.index, choice.values))]
    out = {m: float(rows[m].mean()) for m in METRICS}
    out["new_clipping"] = float(rows["new_clipping"].mean())
    out["ms"] = float(rows["ms"].mean())
    out["share"] = {k: round(v, 3) for k, v in choice.value_counts(normalize=True).items()}
    return out


def flicker_estimate(share: dict) -> float | None:
    p = E / "temporal_uve38k" / "all_rows.csv"
    if not p.is_file():
        return None
    t = pd.read_csv(p)
    base = t[t.branch == "original"].set_index(["video", "clip"])["warp_error"]
    t = t.join(base.rename("w0"), on=["video", "clip"])
    f = (t.warp_error - t.w0).groupby(t.branch).mean().to_dict()     # extra warp error over the original
    return float(sum(w * f.get(b, np.nan) for b, w in share.items()))


def run(val="lsui_val400", tests=("lsui_test400", "uieb_test400")) -> dict:
    from ..config import PipelineConfig
    safety = PipelineConfig.load(None).safety
    vpi, vdec = load(val)
    branches = sorted(set(vpi.branch) - {"selective", "undive"})   # UnDIVE: artefacts (clipping 0.19) and 0.5 s/img
    rules = {}
    for k, o in ORDERS.items():
        rules[k] = lambda pi, dec, o=o: choose_by_order(pi, dec, o, safety)
    for k, b in FIXED.items():
        rules[k] = lambda pi, dec, b=b: pd.Series(b, index=dec.image.values)
    res = {"validation": val, "rules": {}}
    for k, f in rules.items():
        res["rules"][k] = score(vpi, f(vpi, vdec))
    # V6: 5-fold cross-validated on validation
    imgs = np.array(sorted(vdec.image))
    rng = np.random.default_rng(0)
    rng.shuffle(imgs)
    folds, parts = np.array_split(imgs, 5), []
    for i in range(5):
        te = set(folds[i])
        tr_pi, te_pi = vpi[~vpi.image.isin(te)], vpi[vpi.image.isin(te)]
        tr_d, te_d = vdec[~vdec.image.isin(te)], vdec[vdec.image.isin(te)]
        parts.append(learned(tr_pi, tr_d, te_pi, te_d, branches, safety)[0])
    res["rules"]["V6_learned"] = score(vpi, pd.concat(parts))
    # pre-registered selection
    ok = {k: v for k, v in res["rules"].items() if v["new_clipping"] <= MAX_CLIP}
    df = pd.DataFrame(ok).T
    rank = pd.concat([df[m].rank(ascending=s < 0) for m, s in METRICS.items()], axis=1).mean(axis=1)
    for k in ok:
        res["rules"][k]["mean_rank"] = float(rank[k])
    best = rank.min()
    tied = [k for k in ok if rank[k] - best < 0.25]
    chosen = min(tied, key=lambda k: ok[k]["ms"])
    res["chosen"] = chosen
    res["rule_text"] = {"drop_if_new_clipping_gt": MAX_CLIP, "score": "mean rank over PSNR, SSIM, LPIPS, CIEDE2000",
                        "tie": "< 0.25 rank -> faster"}
    for k, v in res["rules"].items():
        v["flicker_estimate"] = flicker_estimate(v["share"])
    # one-time test evaluation: chosen rule, current rule and the single branches, for context
    res["test"] = {}
    for t in tests:
        if not (E / t / "per_image.csv").is_file():
            continue
        tpi, tdec = load(t)
        row = {}
        for k in {chosen, "V0_current", "V1_uvenet", "V2_uvenet_s"}:
            if k == "V6_learned":
                ch = learned(vpi, vdec, tpi, tdec, branches, safety)[0]
            else:
                ch = rules[k](tpi, tdec)
            row[k] = score(tpi, ch)
        row["original"] = score(tpi, pd.Series("original", index=tdec.image.values))
        res["test"][t] = row
    out = E / "rule_study.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
