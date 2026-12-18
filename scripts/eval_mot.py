"""Score trackers on a labelled clip (MOT metrics: MOTA, IDF1, ID switches) using PERSON boxes.

  python scripts/eval_mot.py --video data/local/raw_clips/clipC.mp4 --gt data/local/clipC_mot/gt/gt.txt \
         --weights runs/yolo11m/weights/best.pt --trackers bytetrack botsort

GT: CVAT 'MOT 1.1' export (frame numbers are 1-based). The detector runs ONCE and every tracker sees identical
detections, so differences are due to the tracker only. The clip must NOT be in the training data."""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.mot_metrics import load_mot_txt, save_mot_txt, evaluate


def run_tracker(tracker, person_dets, frames_for_tracker=None):
    """person_dets: list of (boxes, conf) per frame. Returns {frame(1-based): [(id,x1,y1,x2,y2,conf)]}."""
    out = {}
    for i, (b, c) in enumerate(person_dets):
        frame = frames_for_tracker[i] if frames_for_tracker is not None else None
        tr = tracker.update(b, c, frame)
        out[i + 1] = [(int(r[4]), r[0], r[1], r[2], r[3], r[5]) for r in tr]
    return out


def to_eval(pred):
    return {f: (np.array([r[0] for r in v]), np.array([r[1:5] for r in v], float)) for f, v in pred.items() if v}


def main():
    import cv2
    from pipeline.detector import Detector, load_thresholds
    from pipeline.tracking import PersonTracker
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--trackers", nargs="+", default=["bytetrack", "botsort"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--name", default="mot")
    ap.add_argument("--thresholds", default=str(ROOT / "configs" / "thresholds.json"))
    a = ap.parse_args()
    gt = load_mot_txt(a.gt)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    det = Detector(a.weights, imgsz=a.imgsz, thresholds=load_thresholds(a.thresholds))
    dets, frames = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        dets.append(det(fr).get("person")); frames.append(fr)
    cap.release()
    print(f"{len(frames)} frames, GT frames: {len(gt)}")
    results = {}
    out_dir = ROOT / "outputs" / "mot"
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in a.trackers:
        pred = run_tracker(PersonTracker(t, fps), dets, frames)
        save_mot_txt(out_dir / f"{a.name}_{t}.txt", pred)
        results[t] = evaluate(gt, to_eval(pred), a.iou)
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "tables" / f"{a.name}_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    cols = ["MOTA", "IDF1", "ID_switches", "FP", "FN", "MostlyTracked", "MostlyLost", "GT_tracks", "Hyp_tracks"]
    print(f"{'tracker':<10}" + "".join(f"{c:>13}" for c in cols))
    for t, r in results.items():
        print(f"{t:<10}" + "".join(f"{r[c]:>13.3f}" if isinstance(r[c], float) else f"{r[c]:>13}" for c in cols))


if __name__ == "__main__":
    main()
