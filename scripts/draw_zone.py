"""Click the danger-zone polygon on a video frame and save it as a zone file.

  python scripts/draw_zone.py --video data/local/raw_clips/D1.mp4 --out configs/zones/D1.json [--frame 150]

A zone is ONE area of the image (for example the ground where people work), drawn ONCE per clip. It applies to every
frame of the clip. It does not depend on who is in the frame: the system raises an alert when a person whose feet are
inside the area has no helmet/vest for 3 s in a row.

Controls
  Enter or D ........ next second          Backspace or A ... previous second
  click the BAR at the bottom ........... jump to that moment of the clip
  left click ........ add a corner          right click or U .. undo last corner      C ... clear all corners
  S ................. SAVE (needs 3+ corners)                  Esc ... quit without saving
Closing the window with the X button does NOT save. Dark fade-in frames are skipped at start.
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAD_H, BAR_H = 48, 40


def pick_frame(path, start=0, min_mean=15.0, max_skip=300):
    """First frame at or after `start` whose average brightness is at least min_mean. Returns (frame, index)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    for k in range(max_skip):
        ok, f = cap.read()
        if not ok:
            break
        if float(f.mean()) >= min_mean:
            cap.release()
            return f, int(start) + k
    cap.release()
    raise SystemExit("no bright frame found - the video looks black. Try a later --frame, or check the file with VLC.")


def read_frame(cap, idx):
    """Frame number idx of an open video, or None if it cannot be read."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    return f if ok else None


def bar_to_frame(x, width, n_frames):
    """Frame index for a click at pixel x on a progress bar that is `width` pixels wide."""
    if n_frames < 2 or width <= 0:
        return 0
    return int(max(0, min(n_frames - 1, round(x / width * (n_frames - 1)))))


def seek_target(cur, key, fps, n_frames):
    """New frame index after a key press (Enter/D = +1 s, Backspace/A = -1 s), or None if the key does not move."""
    sec = max(1, int(round(fps)))
    delta = {13: sec, ord("d"): sec, 8: -sec, ord("a"): -sec}.get(key)
    return None if delta is None else int(max(0, min(n_frames - 1, cur + delta)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--name", default="danger_zone_1")
    ap.add_argument("--out", default=str(ROOT / "configs" / "zone.json"))
    a = ap.parse_args(argv)
    cap, n_frames, fps_v, cur = None, 0, 25.0, 0
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            sys.exit(f"cannot read image: {a.image}")
    elif a.video:
        img, idx = pick_frame(a.video, a.frame)
        print(f"starting at frame {idx}" + (f" (skipped {idx - a.frame} dark frames)" if idx != a.frame else ""))
        cap = cv2.VideoCapture(str(a.video))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cur = idx
    else:
        sys.exit("give --video or --image")
    can_seek = cap is not None and n_frames > 2
    H, W = img.shape[:2]
    scale = min(1.0, 1400 / W)
    Ws, Hs = int(W * scale), int(H * scale)
    pts, state = [], {"seek": None}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            if y >= HEAD_H + Hs:                                   # click on the progress bar at the bottom
                if can_seek:
                    state["seek"] = bar_to_frame(x, Ws, n_frames)
            elif y >= HEAD_H:                                      # click on the picture: add a corner
                pts.append((int(x / scale), int((y - HEAD_H) / scale)))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow("zone")
    cv2.setMouseCallback("zone", on_mouse)
    while True:
        if state["seek"] is not None and can_seek:
            f = read_frame(cap, state["seek"])
            if f is not None and f.shape[:2] == (H, W):
                img, cur = f, state["seek"]
            state["seek"] = None
        vis = cv2.resize(img, (Ws, Hs)) if scale < 1 else img.copy()
        sp = [(int(x * scale), int(y * scale)) for x, y in pts]
        for p in sp:
            cv2.circle(vis, p, 5, (0, 0, 255), -1)
        if len(sp) > 1:
            cv2.polylines(vis, [np.array(sp)], len(sp) > 2, (0, 0, 255), 2)
        head = np.zeros((HEAD_H, Ws, 3), np.uint8)
        cv2.putText(head, "Enter/D: next second | Backspace/A: back | click bottom bar: jump | click picture: corner | right-click/U: undo",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(head, f"S: SAVE zone ({len(pts)} corners, need 3+) | C: clear | Esc: quit without saving      time {cur / fps_v:5.1f}s",
                    (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        bar = np.full((BAR_H, Ws, 3), 60, np.uint8)
        if can_seek:
            x = int(cur / (n_frames - 1) * (Ws - 1))
            cv2.rectangle(bar, (0, 10), (x, BAR_H - 10), (0, 140, 255), -1)
            cv2.line(bar, (x, 0), (x, BAR_H), (255, 255, 255), 3)
        cv2.imshow("zone", np.vstack([head, vis, bar]))
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            print("quit without saving")
            break
        if k == ord("u") and pts:
            pts.pop()
        elif k == ord("c"):
            pts.clear()
        elif k == ord("s"):
            if len(pts) < 3:
                print("need at least 3 corners before saving")
            else:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps({"name": a.name, "ref_resolution": [W, H], "polygon": pts}, indent=2))
                print("saved", a.out, pts)
                break
        elif can_seek:
            t = seek_target(cur, k, fps_v, n_frames)
            if t is not None:
                state["seek"] = t
    cv2.destroyAllWindows()
    if cap is not None:
        cap.release()


if __name__ == "__main__":
    main()
