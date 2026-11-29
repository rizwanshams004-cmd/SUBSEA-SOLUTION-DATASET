"""Rule study replays selection rules on per-image tables: check it on a synthetic table."""
import numpy as np
import pandas as pd

from uwinspect.enhance import rule_study as R


def _tables(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows, dec = [], []
    for i in range(n):
        cond, hint = [("clear", "original"), ("moderate", "conservative"), ("strong", "uvenet")][i % 3]
        dec.append({"image": f"{i}.jpg", "condition": cond, "hint": hint, "selected": "x", "trace": ""})
        for b, gain in [("original", 0), ("conservative", 0.5), ("conservative_fusion", 1), ("uvenet_s", 2), ("uvenet", 2.2)]:
            rows.append({"image": f"{i}.jpg", "branch": b, "psnr": 17 + gain + rng.normal(0, .1), "ssim": .7 + gain / 20,
                         "lpips": .4 - gain / 20, "ciede2000": 15 - gain, "uciqe": .3 + (i % 3) / 10, "uiqm": 1 + i % 3,
                         "structure_vs_input": 1.0 if b != "conservative" else 0.5, "edge_recall_vs_input": 1.0,
                         "new_clipping": 0.0, "ms": 10 + 100 * (b == "uvenet")})
    return pd.DataFrame(rows), pd.DataFrame(dec)


class Safety:
    min_structure, min_edge_recall, max_new_clipping = 0.9, 0.9, 0.01


def test_order_rule_respects_safety_and_falls_through():
    pi, dec = _tables()
    ch = R.choose_by_order(pi, dec, R.ORDERS["V0_current"], Safety)
    # moderate images: conservative fails the structure check -> conservative_fusion
    assert set(ch[dec[dec.hint == "conservative"].image]) == {"conservative_fusion"}
    assert set(ch[dec[dec.hint == "original"].image]) == {"original"}
    assert set(ch[dec[dec.hint == "uvenet"].image]) == {"uvenet"}
    v5 = R.choose_by_order(pi, dec, R.ORDERS["V5_reordered_plus"], Safety)
    assert set(v5[dec[dec.hint == "original"].image]) == {"uvenet_s"}


def test_score_and_best_branch_and_learned():
    pi, dec = _tables()
    s = R.score(pi, pd.Series("uvenet", index=dec.image.values))
    assert s["share"] == {"uvenet": 1.0} and s["psnr"] > 19
    assert set(R.best_branch(pi, ["original", "uvenet_s", "uvenet"])) == {"uvenet"}
    tr, te = dec.image[:40], dec.image[40:]
    pred, _ = R.learned(pi[pi.image.isin(tr)], dec[dec.image.isin(tr)], pi[pi.image.isin(te)], dec[dec.image.isin(te)],
                        ["original", "uvenet_s", "uvenet"], Safety)
    assert len(pred) == 20 and set(pred) <= {"original", "uvenet_s", "uvenet"}
