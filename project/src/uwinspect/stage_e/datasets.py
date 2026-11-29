"""Paired underwater benchmarks and their fixed, versioned test splits.

A paired dataset = raw underwater image + a 'reference' image. IMPORTANT for the
thesis: in LSUI and UIEB the reference is NOT ground truth. It is the output of an
existing enhancement method that human volunteers preferred. A high PSNR therefore
means "close to the preferred enhancement", not "physically correct colours".

Leakage (a model must not be scored on images it was trained on):
  UnDIVE  : pre-trained on UIEB (all 890 pairs) and fine-tuned on UVE-38K, so UIEB scores are not fair
  UVE-Net : trained on UVEB only (its README says UIEB was not used)
  LSUI    : used by neither model, so it is the clean benchmark here
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from ..paths import DATA, PROJECT_ROOT, REPO_DATASETS

SPLITS_DIR = PROJECT_ROOT / "configs" / "splits"


@dataclass
class PairedDataset:
    name: str
    input_dir: Path
    ref_dir: Path
    trained_on_by: tuple[str, ...]  # branches that saw these images in training

    def pairs(self) -> list[str]:
        ins = {p.name for p in self.input_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        refs = {p.name for p in self.ref_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        return sorted(ins & refs)


DATASETS = {
    "lsui": PairedDataset("lsui", REPO_DATASETS / "underwater_enhancement/lsui_dataset/LSUI/input",
                          REPO_DATASETS / "underwater_enhancement/lsui_dataset/LSUI/GT", ()),
    "uieb": PairedDataset("uieb", DATA / "uieb/raw-890/raw-890", DATA / "uieb/reference-890/reference-890",
                          ("undive",)),
}


def test_split(ds: PairedDataset, n: int, seed: int = 0) -> list[str]:
    """Fixed random test subset, written once to configs/splits/ and then reused,
    so every run and every teammate evaluates exactly the same images."""
    path = SPLITS_DIR / f"{ds.name}_test_{n}_seed{seed}.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").split()
    names = ds.pairs()
    rnd = random.Random(seed)
    chosen = sorted(rnd.sample(names, min(n, len(names))))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return chosen


def val_split(ds: PairedDataset, n: int, seed: int = 1, test_n: int = 400, test_seed: int = 0) -> list[str]:
    """Fixed VALIDATION subset, guaranteed disjoint from the test split. Used to design and tune
    selection rules; the test split is only used afterwards, once."""
    path = SPLITS_DIR / f"{ds.name}_val_{n}_seed{seed}.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").split()
    test = set(test_split(ds, test_n, test_seed))
    pool = [x for x in ds.pairs() if x not in test]
    chosen = sorted(random.Random(seed).sample(pool, min(n, len(pool))))
    assert not set(chosen) & test
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return chosen


def split_fingerprint(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]
