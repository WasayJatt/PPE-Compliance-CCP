"""Dry run of the whole loop with a fake detector/tracker on a synthetic video (no GPU / no Ultralytics needed)."""
import json, tempfile
from pathlib import Path
import numpy as np
import cv2
from pipeline.detector import Dets
from pipeline.violation import ViolationEngine
from pipeline.run import run_pipeline


class FakeDetector:
    """One walking person without a helmet (wearing a vest) for the whole clip."""
    def __init__(self):
        self.i = 0

    def __call__(self, frame):
        x = 100 + self.i * 2
        self.i += 1
        return Dets([[x, 150, x + 80, 400], [x + 15, 150, x + 65, 185], [x + 5, 220, x + 75, 320]],
                    [0.9, 0.8, 0.85], ["person", "no_helmet", "vest"])


class FakeTracker:
    def update(self, boxes, conf, frame):
        return np.array([[*b, 1, c] for b, c in zip(boxes, conf)], float).reshape(-1, 6)


def test_dry_run_one_alert():
    tmp = Path(tempfile.mkdtemp())
    vid = tmp / "in.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 480))
    for _ in range(150):
        w.write(np.zeros((480, 640, 3), np.uint8))
    w.release()
    poly = [(0, 0), (640, 0), (640, 480), (0, 480)]
    eng = ViolationEngine(poly, "z")
    summary, alerts = run_pipeline(vid, FakeDetector(), FakeTracker(), eng, poly, out_video=tmp / "out.mp4",
                                   name="dry", outdir=tmp / "out")
    assert summary["frames"] == 150
    assert len(alerts) == 1 and alerts[0]["type"] == "no_helmet"
    lines = (tmp / "out" / "alerts" / "dry.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["track_id"] == 1
    assert (tmp / "out" / "tables" / "latency_dry.json").exists()
    assert list((tmp / "out" / "snapshots" / "dry").glob("*.jpg"))
