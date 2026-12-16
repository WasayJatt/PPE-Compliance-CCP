"""Look at every downloaded video and propose a role for each (train / val / test / demo / skip).

  python scripts/triage_videos.py --dir data/local/downloads --weights runs/rtdetr_l/weights/best.pt \
         --site Pexels --licence "Pexels licence"
  -> prints a table and writes data/local/clips_draft.csv (the format scripts/prepare_clips.py reads)

For each video it measures: size and length, whether the camera is FIXED or MOVING (global image shift between
frames 0.5 s apart), and - with --weights - how many people are visible, how big they are (close-up or wide shot)
and how many helmets / bare heads / vests / bare torsos the detector sees. These are SUGGESTIONS: open the csv,
look at the table, change roles you disagree with, and fill in url / author for every row.
Rows named '#skip_...' are ignored by prepare_clips.py.
"""
import argparse, csv, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
FIELDS = ["src", "name", "role", "start", "duration", "frames", "url", "site", "licence", "author", "note"]
CAPS = {"train": 40, "val": 40, "test": 40, "demo": 60}      # seconds kept at most; tracking clip C1 is capped at 30


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"opened": False}
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps == fps and 1 <= fps <= 240 else 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    r = {"opened": True, "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "fps": fps, "n": n, "dur": n / fps if n > 0 else 0.0}
    cap.release()
    return r


def camera_motion(path, pairs=16):
    """(median, 90th percentile) global image shift in pixels on a 320-px-wide image between frames 0.5 s apart."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps == fps and 1 <= fps <= 240 else 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(0.5 * fps)))
    if n < step + 2:
        return None
    starts = np.linspace(0, n - step - 1, num=min(pairs, max(1, (n - step) // step))).astype(int)
    win, mags = None, []
    for s in starts:
        g = []
        for idx in (int(s), int(s) + step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            if not ok:
                break
            g.append(cv2.cvtColor(cv2.resize(f, (320, max(2, int(f.shape[0] * 320 / f.shape[1])))), cv2.COLOR_BGR2GRAY).astype(np.float32))
        if len(g) < 2:
            continue
        if win is None or win.shape != g[0].shape:
            win = cv2.createHanningWindow((g[0].shape[1], g[0].shape[0]), cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(g[0], g[1], win)
        mags.append(float(np.hypot(dx, dy)))
    cap.release()
    return (float(np.median(mags)), float(np.percentile(mags, 90))) if mags else None


def is_static(motion):
    return None if motion is None else (motion[0] < 0.8 and motion[1] < 2.5)


def detection_stats(path, detect, k=10):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    persons, hf, cnt = [], [], Counter()
    for i in np.linspace(0.1 * n, 0.9 * n, k).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        d = detect(frame)
        pb, _ = d.get("person")
        persons.append(len(pb))
        if len(pb):
            hf += list((pb[:, 3] - pb[:, 1]) / frame.shape[0])
        for c in ("helmet", "no_helmet", "vest", "no_vest"):
            cnt[c] += len(d.get(c)[0])
    cap.release()
    return {"persons": float(np.mean(persons)) if persons else 0.0, "hf": float(np.median(hf)) if hf else None, **cnt}


def existing_counts(root=ROOT):
    """Return the highest existing A/B/C/D clip number for each local clip prefix."""
    counts = Counter()
    clip_dir = Path(root) / "data" / "local" / "raw_clips"
    for path in clip_dir.glob("*.mp4"):
        match = re.fullmatch(r"([ABCD])(\d+)", path.stem, re.IGNORECASE)
        if match:
            prefix, number = match.groups()
            prefix = prefix.upper()
            counts[prefix] = max(counts[prefix], int(number))
    return counts


def assign(rows, min_h=480, existing=None):
    """rows: dicts with opened,h,dur,static,persons,hf,violations. Adds role/name/reason. Pure function (tested)."""
    for r in rows:
        r["role"], r["name"], r["reason"] = "", "", ""
        if not r["opened"]:
            r["reason"] = "cannot open"
        elif r["h"] < min_h:
            r["reason"] = f"too small (<{min_h} px high)"
        elif r["dur"] < 2:
            r["reason"] = "too short (<2 s)"
        elif r.get("hf") is not None and r["hf"] > 0.5:
            r["reason"] = "close-up (people fill the frame)"
    cand = [r for r in rows if not r["reason"]]
    static = [r for r in cand if r["static"] is True]
    moving = [r for r in cand if r["static"] is not True]
    viol = lambda r: r.get("violations") or 0
    ppl = lambda r: r.get("persons") or 0
    c1 = None
    long_static = [r for r in static if r["dur"] >= 15 and ppl(r) >= 2] or [r for r in static if r["dur"] >= 10]
    if long_static:
        c1 = max(long_static, key=lambda r: (ppl(r), r["dur"]))
        c1["role"] = "test"
    rest = [r for r in static if r is not c1]
    demo = None
    if rest:
        pool = [r for r in rest if r["dur"] >= 8] or rest
        demo = max(pool, key=lambda r: (viol(r), r["dur"]))
        demo["role"] = "demo"
    rest = sorted([r for r in rest if r is not demo], key=lambda r: (-viol(r), -r["dur"]))
    for i, r in enumerate(rest):
        r["role"] = "test" if i < 2 else ("val" if i < 4 else "train")
    for r in moving:
        r["role"] = "train"
    letter = {"train": "A", "val": "B", "test": "C", "demo": "D"}
    counters = Counter({role: (existing or {}).get(prefix, 0) for role, prefix in letter.items()})
    for r in ([c1] if c1 else []) + [x for x in rows if x is not c1 and x["role"]]:
        counters[r["role"]] += 1
        r["name"] = f"{letter[r['role']]}{counters[r['role']]}"
        cap_s = 30 if r is c1 else CAPS[r["role"]]
        r["keep_s"] = cap_s if r["dur"] > cap_s else ""
    return c1


def describe(r):
    bits = []
    if r.get("static") is not None:
        bits.append("fixed camera" if r["static"] else "moving camera")
    if r.get("persons") is not None:
        bits.append(f"{r['persons']:.1f} people/frame")
    if r.get("hf") is not None:
        bits.append(f"people {100 * r['hf']:.0f}% of frame height")
    if r.get("violations") is not None:
        bits.append(f"{r['no_helmet']} bare heads, {r['no_vest']} no-vest, {r['helmet']} helmets, {r['vest']} vests seen")
    return "; ".join(bits)


def main(argv=None, detect_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "data" / "local" / "clips_draft.csv"))
    ap.add_argument("--min-height", type=int, default=480, help="skip videos shorter than this many pixels")
    ap.add_argument("--site", default="")
    ap.add_argument("--licence", default="")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    files = sorted(p for p in (d.rglob("*") if a.recursive else d.glob("*")) if p.suffix.lower() in VIDEO_EXT)
    if not files:
        sys.exit(f"no video files found in {d} (looked for {sorted(VIDEO_EXT)})")
    if detect_fn is None and a.weights:
        from pipeline.detector import Detector
        det = Detector(a.weights, imgsz=a.imgsz, thresholds={k: 0.30 for k in ("person", "helmet", "no_helmet", "vest", "no_vest")})
        detect_fn = det
    rows = []
    for p in files:
        r = {"path": p, **probe(p)}
        if r["opened"] and r["dur"] >= 2:
            r["static"] = is_static(camera_motion(p))
            if detect_fn is not None:
                st = detection_stats(p, detect_fn)
                r.update(persons=st["persons"], hf=st["hf"], helmet=st["helmet"], no_helmet=st["no_helmet"],
                         vest=st["vest"], no_vest=st["no_vest"], violations=st["no_helmet"] + st["no_vest"])
        rows.append(r)
        print(f"  checked {p.name}")
    for r in rows:
        r.setdefault("static", None); r.setdefault("persons", None); r.setdefault("hf", None)
        r.setdefault("violations", None); r.setdefault("h", 0); r.setdefault("dur", 0.0)
    c1 = assign(rows, a.min_height, existing_counts())
    order = {"test": 0, "demo": 1, "val": 2, "train": 3, "": 4}
    rows.sort(key=lambda r: (order[r["role"]], r["name"]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            note = (f"SKIP: {r['reason']}" if r["reason"] else describe(r)) + ("  <- tracking clip (keep 30 s)" if r is c1 else "")
            w.writerow({"src": str(Path(r["path"]).resolve()), "name": r["name"] or f"#skip_{Path(r['path']).stem}",
                        "role": r["role"], "start": "", "duration": r.get("keep_s", ""), "frames": "", "url": "",
                        "site": a.site, "licence": a.licence, "author": "", "note": note})
    print(f"\n{'file':<34}{'role':<7}{'name':<6}{'sec':>6}{'px':>6}  notes")
    for r in rows:
        print(f"{Path(r['path']).name[:33]:<34}{r['role'] or 'SKIP':<7}{r['name']:<6}{r['dur']:>6.0f}{r['h']:>6}  "
              f"{r['reason'] or describe(r)}")
    cnt = Counter(r["role"] for r in rows if r["role"])
    print("\nclips per role:", dict(cnt), "| skipped:", sum(1 for r in rows if not r["role"]))
    if c1 is None:
        print("[warn] no FIXED-camera clip of 10 s or more was found: you need one for the tracking test and one for the demo")
    elif not cnt.get("demo"):
        print("[warn] no second fixed-camera clip for the demo (D1): the tracking clip can double as the demo clip")
    print(f"wrote {out}\nnext: open it, fix roles/names, fill url + author, save as data/local/clips.csv, then run prepare_clips.py")


if __name__ == "__main__":
    main()
