"""LIACi -> YOLO conversion: official split respected, labels valid. Skipped without LIACi."""
import json

import pytest

from uwinspect.detection import liaci

pytestmark = pytest.mark.skipif(not (liaci.LIACI / "coco-labels.json").is_file(), reason="LIACi not downloaded")


def test_official_split_is_respected():
    sp = liaci.splits()
    assert len(sp["test"]) == 191                          # authors' test set
    assert len(sp["train"]) + len(sp["val"]) == 1370        # authors' train set
    assert not set(sp["train"]) & set(sp["val"])
    assert not (set(sp["train"]) | set(sp["val"])) & set(sp["test"])


def test_labels_are_normalised_and_complete():
    labels = liaci.yolo_labels()
    coco = json.load(open(liaci.LIACI / "coco-labels.json", encoding="utf-8"))
    assert len(labels) == len(coco["images"]) == 1893
    n_lines = sum(len(v) for v in labels.values())
    assert n_lines >= len(coco["annotations"])             # multi-part polygons add lines
    for lines in list(labels.values())[:200]:
        for line in lines:
            parts = line.split()
            assert 0 <= int(parts[0]) < len(liaci.CLASSES)
            xy = list(map(float, parts[1:]))
            assert len(xy) % 2 == 0 and len(xy) >= 6
            assert all(0.0 <= v <= 1.0 for v in xy)
