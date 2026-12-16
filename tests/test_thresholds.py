import importlib.util, json, tempfile
from pathlib import Path
import numpy as np
from pipeline.detector import load_thresholds

_spec = importlib.util.spec_from_file_location("tune_thresholds", Path(__file__).resolve().parents[1] / "scripts" / "tune_thresholds.py")
tt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tt)
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def _data(n_found=90, n_gt=100, seed=0, tiny_gt=0):
    """n_gt images, one 40x60 GT each (class 0). n_found of them get a correct detection (conf 0.3-0.95);
    60 extra images get a false detection with conf 0.05-0.5. The last tiny_gt GTs are 4px boxes."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_gt):
        big = i < n_gt - tiny_gt
        gb = np.array([[100, 100, 140, 160]] if big else [[100, 100, 104, 104]], float)
        if i < n_found:
            out.append((np.array([0]), gb, np.array([0]), np.array([rng.uniform(0.3, 0.95)]), gb.copy(), 200))
        else:
            out.append((np.array([0]), gb, np.zeros(0, int), np.zeros(0), np.zeros((0, 4)), 200))
    for _ in range(60):
        out.append((np.zeros(0, int), np.zeros((0, 4)), np.array([0]), np.array([rng.uniform(0.05, 0.5)]),
                    np.array([[10, 10, 50, 70]], float), 200))
    return out


def test_choose_highest_threshold_meeting_target():
    rec, prec, f2, n_gt = tt.sweep(_data(), 0, GRID)
    assert n_gt == 100 and abs(rec[0] - 0.9) < 1e-9
    t, met = tt.choose(rec, prec, f2, GRID, 0.80)
    i = int(np.argmin(np.abs(GRID - t)))
    assert met and rec[i] >= 0.80
    assert i + 1 >= len(GRID) or rec[i + 1] < 0.80          # the next threshold up would miss the target


def test_unreachable_target_falls_back_to_best_f2():
    rec, prec, f2, _ = tt.sweep(_data(), 0, GRID)
    t, met = tt.choose(rec, prec, f2, GRID, 0.95)           # only 90 of 100 can ever be found
    assert not met and t == float(GRID[int(np.argmax(f2))])


def test_ignore_rule_changes_denominator():
    rec, prec, f2, n_gt = tt.sweep(_data(tiny_gt=10), 0, GRID, min_frac=0.05)   # 4px / 200px = 0.02 < 0.05
    assert n_gt == 90 and abs(rec[0] - 1.0) < 1e-9          # the 10 unfound GTs are the tiny ones -> not scored


def test_nested_threshold_file_loads_everywhere():
    p = Path(tempfile.mkdtemp()) / "t.json"
    p.write_text(json.dumps({"weights": "x.pt", "thresholds": {"person": 0.41, "no_helmet": 0.33},
                             "table": {"person": {"gt": 5}}}))
    thr = load_thresholds(str(p))
    assert thr["person"] == 0.41 and thr["no_helmet"] == 0.33 and thr["vest"] == 0.25
    assert all(isinstance(v, float) for v in thr.values()) and min(thr.values()) > 0
