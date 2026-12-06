import numpy as np
from pipeline.mot_metrics import evaluate


def _seq(n, ids_fn):
    out = {}
    for f in range(1, n + 1):
        ids, boxes = [], []
        for k, tid in ids_fn(f):
            ids.append(tid); boxes.append([10 * k + f, 50 * k, 10 * k + f + 40, 50 * k + 100])
        out[f] = (np.array(ids), np.array(boxes, float))
    return out


def test_perfect_tracking():
    gt = _seq(50, lambda f: [(1, 1), (2, 2)])
    r = evaluate(gt, gt)
    assert r["MOTA"] == 1.0 and r["IDF1"] == 1.0 and r["ID_switches"] == 0


def test_one_id_switch_counted():
    gt = _seq(50, lambda f: [(1, 1)])
    pred = _seq(50, lambda f: [(1, 7 if f <= 25 else 8)])
    r = evaluate(gt, pred)
    assert r["ID_switches"] == 1
    assert r["MOTA"] < 1.0 and r["IDF1"] < 1.0
    assert abs(r["IDF1"] - 0.5) < 0.05


def test_missed_and_false_positive():
    gt = _seq(10, lambda f: [(1, 1)])
    pred = _seq(10, lambda f: [(1, 1)] if f > 5 else [])
    r = evaluate(gt, pred)
    assert r["FN"] == 5 and r["FP"] == 0 and abs(r["MOTA"] - 0.5) < 1e-9
    pred2 = _seq(10, lambda f: [(1, 1), (2, 9)])
    r2 = evaluate(gt, pred2)
    assert r2["FP"] == 10
