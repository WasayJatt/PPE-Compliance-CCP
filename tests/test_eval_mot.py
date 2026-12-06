import importlib.util
from pathlib import Path
import numpy as np
from pipeline.mot_metrics import evaluate

_spec = importlib.util.spec_from_file_location("eval_mot", Path(__file__).resolve().parents[1] / "scripts" / "eval_mot.py")
eval_mot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_mot)


class IdentityTracker:
    """Gives ids by detection order (valid when detections keep their order) - stands in for ByteTrack."""
    def update(self, boxes, conf, frame):
        return np.array([[*b, i + 1, c] for i, (b, c) in enumerate(zip(boxes, conf))], float).reshape(-1, 6)


def test_run_tracker_and_scoring_roundtrip():
    dets, gt = [], {}
    for f in range(1, 31):
        b = np.array([[10 + f, 20, 60 + f, 160], [300 - f, 40, 350 - f, 190]], float)
        dets.append((b, np.array([0.9, 0.8])))
        gt[f] = (np.array([1, 2]), b)
    pred = eval_mot.run_tracker(IdentityTracker(), dets)
    r = evaluate(gt, eval_mot.to_eval(pred))
    assert r["MOTA"] == 1.0 and r["IDF1"] == 1.0 and r["ID_switches"] == 0
