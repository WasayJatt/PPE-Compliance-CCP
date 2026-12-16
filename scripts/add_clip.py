"""Trim + standardise a downloaded video and LOG where it came from (licence trail for the report).

  python scripts/add_clip.py --src "C:/Users/you/Downloads/site.mp4" --name A1 --role train --start 5 --duration 40 \
      --url "https://www.pexels.com/video/..." --site Pexels --licence "Pexels licence" --author "Name"

Output: data/local/raw_clips/<name>.mp4 at 25 fps (height capped at 1080, never upscaled unless --height is given),
no audio. One row is appended to docs/footage_sources.csv. Uses only OpenCV (no ffmpeg needed).
role = train | val | test | demo (a note for you; the split itself is set in configs/sources.yaml).
"""
import argparse, csv, sys
from datetime import date
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["clip", "role", "source_file", "url", "site", "licence", "author", "start_s", "duration_s",
          "out_fps", "out_size", "date_added"]
HINT = {"train": "extract ~24 frames", "val": "extract ~20 frames", "test": "extract ~30 frames (and label tracks for MOT if this is your tracking clip)",
        "demo": "no labeling needed; run the pipeline on it"}


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--role", required=True, choices=["train", "val", "test", "demo"])
    ap.add_argument("--start", type=float, default=0.0, help="start second in the source video")
    ap.add_argument("--duration", type=float, default=None, help="seconds to keep (default: rest of the video)")
    ap.add_argument("--height", type=int, default=0, help="force output height (default: keep, but cap at 1080)")
    ap.add_argument("--url", default="")
    ap.add_argument("--site", default="")
    ap.add_argument("--licence", default="")
    ap.add_argument("--author", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    cap = cv2.VideoCapture(str(a.src))
    if not cap.isOpened():
        sys.exit(f"cannot open '{a.src}'. Check the path (use quotes if it has spaces) and that it is a video file.")
    sfps = cap.get(cv2.CAP_PROP_FPS)
    if not sfps or sfps != sfps or sfps < 1 or sfps > 240:
        sfps = 25.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    avail = (n_src / sfps - a.start) if n_src > 0 else None
    duration = a.duration if a.duration else avail
    if duration is None:
        sys.exit("cannot tell the video length; pass --duration")
    if avail is not None:
        duration = min(duration, avail)
    if duration <= 0:
        sys.exit(f"--start {a.start}s is past the end of the video ({n_src / sfps:.1f}s long)")
    out_h = a.height if a.height else min(H, 1080)
    out_h -= out_h % 2
    out_w = int(round(W * out_h / H / 2.0) * 2)
    out = Path(root) / "data" / "local" / "raw_clips" / f"{a.name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.force:
        sys.exit(f"{out} already exists (use --force to overwrite)")
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (out_w, out_h))
    if not writer.isOpened():
        sys.exit("could not open the video writer (mp4v). Try a different --name or check disk space.")
    start_idx = int(round(a.start * sfps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    pos, cur, written = start_idx, None, 0
    for k in range(int(duration * 25)):
        idx = int(round(a.start * sfps + k * sfps / 25.0))
        ok = True
        while pos <= idx:
            ok, f = cap.read()
            if not ok:
                break
            cur, pos = f, pos + 1
        if not ok or cur is None:
            break
        fr = cur if (cur.shape[1], cur.shape[0]) == (out_w, out_h) else cv2.resize(
            cur, (out_w, out_h), interpolation=cv2.INTER_AREA if out_h < H else cv2.INTER_LINEAR)
        writer.write(fr)
        written += 1
    cap.release(); writer.release()
    if written == 0:
        out.unlink(missing_ok=True)
        sys.exit("no frames could be read from the source video")
    log = Path(root) / "docs" / "footage_sources.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"clip": a.name, "role": a.role, "source_file": Path(a.src).name, "url": a.url, "site": a.site,
                    "licence": a.licence, "author": a.author, "start_s": a.start, "duration_s": round(written / 25, 2),
                    "out_fps": 25, "out_size": f"{out_w}x{out_h}", "date_added": date.today().isoformat()})
    print(f"wrote {out}  ({written} frames = {written / 25:.1f}s, {out_w}x{out_h} @ 25 fps)  and logged it in {log}")
    if not (a.url and a.licence):
        print("[warn] url / licence not given: fill them in docs/footage_sources.csv before you submit")
    print(f"next ({a.role}): {HINT[a.role]} ->  python scripts/extract_frames.py --clip {a.name} --count 24")


if __name__ == "__main__":
    main()
