"""Click the danger-zone polygon on a frame and save it to configs/zone.json.
  python scripts/draw_zone.py --video data/local/raw_clips/clipD.mp4
Left click = add point, right click = undo, Enter/S = save, Esc = quit."""
import argparse, json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--video", default=None)
ap.add_argument("--image", default=None)
ap.add_argument("--frame", type=int, default=0)
ap.add_argument("--name", default="danger_zone_1")
ap.add_argument("--out", default=str(ROOT / "configs" / "zone.json"))
a = ap.parse_args()
if a.image:
    img = cv2.imread(a.image)
else:
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("cannot read frame")
H, W = img.shape[:2]
scale = min(1.0, 1400 / W)
pts = []


def on_mouse(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN:
        pts.append((int(x / scale), int(y / scale)))
    elif ev == cv2.EVENT_RBUTTONDOWN and pts:
        pts.pop()


cv2.namedWindow("zone"); cv2.setMouseCallback("zone", on_mouse)
while True:
    vis = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img.copy()
    sp = [(int(x * scale), int(y * scale)) for x, y in pts]
    for p in sp:
        cv2.circle(vis, p, 4, (0, 0, 255), -1)
    if len(sp) > 1:
        cv2.polylines(vis, [__import__("numpy").array(sp)], len(sp) > 2, (0, 0, 255), 2)
    cv2.imshow("zone", vis)
    k = cv2.waitKey(30) & 0xFF
    if k == 27:
        break
    if k in (13, ord("s")) and len(pts) >= 3:
        Path(a.out).write_text(json.dumps({"name": a.name, "ref_resolution": [W, H], "polygon": pts}, indent=2))
        print("saved", a.out, pts)
        break
cv2.destroyAllWindows()
