"""Extract frames from a local clip (and optionally pre-annotate them for faster labeling).

  python scripts/extract_frames.py --video data/local/raw_clips/clipA.mp4 --clip clipA --every-sec 1.0
  python scripts/extract_frames.py --video ... --clip clipA --preannotate runs/baseline/weights/best.pt

Frames -> data/local/<clip>/images/, YOLO pre-labels -> data/local/<clip>/labels/ (import into CVAT/Roboflow,
CORRECT EVERY BOX, export back to the same folders). State this pre-annotation workflow in the technical note.
"""
import argparse, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.detector import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--clip", required=True)
ap.add_argument("--every-sec", type=float, default=1.0)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=None)
ap.add_argument("--max-frames", type=int, default=None)
ap.add_argument("--out", default=str(ROOT / "data" / "local"))
ap.add_argument("--preannotate", default=None, help="weights of a (baseline) detector")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=960)
a = ap.parse_args()

model = None
if a.preannotate:
    from pipeline.detector import load_model
    model = load_model(a.preannotate)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, int(round(a.every_sec * fps)))
img_dir = Path(a.out) / a.clip / "images"
lab_dir = Path(a.out) / a.clip / "labels"
img_dir.mkdir(parents=True, exist_ok=True)
lab_dir.mkdir(parents=True, exist_ok=True)
start_f = int(a.start * fps)
end_f = int(a.end * fps) if a.end else n_total
saved = 0
for fi in range(start_f, end_f, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, frame = cap.read()
    if not ok:
        break
    stem = f"{a.clip}_{fi:06d}"
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if model is not None:
        H, W = frame.shape[:2]
        r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        lines = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            name = model.names[int(k)]
            if name in CLASSES:
                x1, y1, x2, y2 = b
                lines.append(f"{CLASSES.index(name)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    saved += 1
    if a.max_frames and saved >= a.max_frames:
        break
cap.release()
print(f"saved {saved} frames from {a.video} (fps={fps:.1f}, step={step} frames) -> {img_dir}")
print("class order for labeling:", CLASSES)
