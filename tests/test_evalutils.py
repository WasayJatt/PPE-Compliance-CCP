import tempfile
from pathlib import Path
import numpy as np
from pipeline.evalutils import match_class, read_gt, label_path, error_attributes, occlusion_score


def test_match_class_counts():
    gt = [[0, 0, 100, 100], [200, 200, 300, 300]]
    pred = [[2, 2, 98, 98], [500, 500, 600, 600]]
    tp, fp, fn = match_class(pred, [0.9, 0.8], gt)
    assert tp == 1 and fp == [1] and fn == [1]


def test_label_path_and_read_gt_with_polygon():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "labels").mkdir(); (tmp / "images").mkdir()
    (tmp / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n3 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n")
    lp = label_path(tmp / "images" / "a.jpg")
    assert lp == tmp / "labels" / "a.txt"
    c, b = read_gt(lp, 100, 200)
    assert list(c) == [0, 3]
    assert np.allclose(b[0], [40, 60, 60, 140]) and np.allclose(b[1], [10, 20, 30, 60])


def test_error_attributes_causes():
    img = np.full((400, 400, 3), 128, np.uint8)
    assert error_attributes(img, [10, 10, 30, 30], "helmet", [])["cause_auto"] == "small_object"
    dark = np.full((400, 400, 3), 20, np.uint8)
    assert error_attributes(dark, [10, 10, 200, 200], "person", [])["cause_auto"] == "lighting"
    persons = [[0, 0, 200, 300], [100, 0, 300, 300]]
    assert occlusion_score([110, 10, 190, 60], "helmet", persons) > 0.9
    assert error_attributes(img, [110, 10, 190, 80], "helmet", persons)["cause_auto"] == "occlusion"
    assert error_attributes(img, [10, 10, 200, 200], "vest", [])["cause_auto"] == "lookalike_or_other"
