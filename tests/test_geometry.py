import numpy as np
from cvat_harness.geometry import box_from_mask, clean_mask, mask_iou, mask_nms
from cvat_harness.types import Candidate


def test_box_is_tight_extent():
    m = np.zeros((20, 20), bool); m[4:9, 3:12] = True
    assert box_from_mask(m) == (3, 4, 12, 9)


def test_clean_keeps_largest_and_fills_holes():
    m = np.zeros((30, 30), bool); m[5:20, 5:20] = True; m[10, 10] = False; m[25, 25] = True
    c = clean_mask(m, min_area=4)
    assert c[10, 10] and not c[25, 25]


def test_nms_merges_sources():
    a = np.zeros((20, 20), bool); a[2:10, 2:10] = True
    mk = lambda s, src: Candidate(mask=a.copy(), score=s, label="x", source=src, box=(2, 2, 10, 10))
    kept = mask_nms([mk(0.9, "A"), mk(0.7, "B")], 0.5)
    assert len(kept) == 1 and kept[0].sources == {"A", "B"}
    assert mask_iou(a, a) == 1.0
