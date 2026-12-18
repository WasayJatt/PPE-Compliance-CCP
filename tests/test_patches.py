"""Tests for the tracker compatibility fix, unknown-state handling and face blurring."""
import numpy as np
from pipeline.violation import ViolationEngine
from pipeline.privacy import blur_faces, head_region
from pipeline.tracking import build_tracker, PersonTracker

POLY = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _p(vest="unknown", vc=0.0):
    return {"track_id": 1, "bbox": [460, 600, 540, 800], "helmet_state": "helmet", "helmet_conf": 0.8,
            "vest_state": vest, "vest_conf": vc}


def _run(person, seconds=10):
    e = ViolationEngine(POLY)
    out = []
    for i in range(int(seconds * 25)):
        out += e.update(i / 25.0, [person])
    return out


def test_unknown_vest_never_alerts():
    assert _run(_p()) == []


def test_low_confidence_violation_never_alerts():
    assert _run(_p("no_vest", 0.30)) == []


def test_confirmed_violation_alerts_once():
    a = _run(_p("no_vest", 0.8))
    assert [x["type"] for x in a] == ["no_vest"] and a[0]["duration_s"] >= 3.0


def test_build_tracker_old_and_new_api():
    class Args:
        track_buffer = 60

    class New:
        def __init__(self, args):
            self.max_frames_lost = args.track_buffer

    class Old:
        def __init__(self, args, frame_rate=30):
            self.fr = frame_rate

    assert build_tracker(New, Args(), 25).max_frames_lost == 50
    assert build_tracker(Old, Args(), 25).fr == 25


def test_real_bytetracker_runs():
    t = PersonTracker("bytetrack", 25.0)
    for _ in range(3):
        out = t.update(np.array([[10, 10, 60, 200]], float), np.array([0.9]), None)
    assert out.shape[1] == 6 and len(out) == 1


def test_face_region_blurred_rest_untouched():
    img = np.random.default_rng(0).integers(0, 255, (400, 200, 3), dtype=np.uint8)
    box = [20, 20, 180, 380]
    out, n = blur_faces(img, [box], use_cascade=False)
    x1, y1, x2, y2 = [int(v) for v in head_region(box)]
    assert n >= 1 and out[y1:y2, x1:x2].std() < img[y1:y2, x1:x2].std() * 0.5
    assert np.array_equal(out[300:], img[300:])
