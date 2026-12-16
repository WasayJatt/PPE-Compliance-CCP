"""Pick evenly spaced frames from a clip and (optionally) pre-label them with a trained model.

  python scripts/extract_frames.py --clip A1 --count 24 --preannotate runs/rtdetr_l/weights/best.pt

Reads data/local/raw_clips/<clip>.mp4 (or --video), writes data/local/<clip>/images/*.jpg and, with --preannotate,
YOLO pre-labels in data/local/<clip>/labels/. Pre-labels are only a starting point: CORRECT EVERY BOX in CVAT.
Frames are chosen by time only (never by where the model fails), which keeps the test set honest.
It refuses to overwrite labels you already have unless you pass --force.
"""
import argparse, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--video", default=None, help="default: data/local/raw_clips/<clip>.mp4")
    ap.add_argument("--count", type=int, default=None, help="number of evenly spaced frames to take")
    ap.add_argument("--every-sec", type=float, default=1.0, help="used when --count is not given")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", default=str(Path(root) / "data" / "local"))
    ap.add_argument("--preannotate", default=None, help="weights of a trained detector, e.g. runs/rtdetr_l/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    video = Path(a.video) if a.video else Path(root) / "data" / "local" / "raw_clips" / f"{a.clip}.mp4"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video}\n(first create it with scripts/add_clip.py --name {a.clip} ...)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    img_dir = Path(a.out) / a.clip / "images"
    lab_dir = Path(a.out) / a.clip / "labels"
    if lab_dir.exists() and any(p.stat().st_size > 0 for p in lab_dir.glob("*.txt")) and not a.force:
        sys.exit(f"{lab_dir} already contains labels (maybe corrected ones). Use --force to overwrite them.")
    start_f = int(a.start * fps)
    end_f = min(int(a.end * fps), n_total) if a.end else n_total
    if end_f - start_f < 2:
        sys.exit("nothing to extract: the clip is too short for the chosen --start/--end")
    if a.count:
        idxs = [start_f + int((i + 0.5) * (end_f - start_f) / a.count) for i in range(a.count)]
    else:
        idxs = list(range(start_f, end_f, max(1, int(round(a.every_sec * fps)))))
    model = None
    if a.preannotate:
        from pipeline.detector import load_model
        model = load_model(a.preannotate)
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        stem = f"{a.clip}_{fi:06d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        if model is not None:
            H, W = frame.shape[:2]
            r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                name = model.names[int(k)]
                if name in CLASSES:
                    x1, y1, x2, y2 = b
                    lines.append(f"{CLASSES.index(name)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                                 f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        saved += 1
    cap.release()
    if saved == 0:
        sys.exit("no frames could be read - is the video file damaged?")
    print(f"saved {saved} frames from {video.name} (fps={fps:.1f}) -> {img_dir}")
    print("pre-labels written" if model is not None else "no pre-labels (add --preannotate <weights> to save labeling time)")
    print("class order for labeling:", CLASSES)


if __name__ == "__main__":
    main()
