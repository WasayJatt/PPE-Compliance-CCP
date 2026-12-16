"""Batch version of add_clip + extract_frames: fill ONE csv, run ONE command.

  python scripts/prepare_clips.py --csv data/local/clips.csv --preannotate runs/rtdetr_l/weights/best.pt

clips.csv columns (see docs/clips_template.csv):
  src,name,role,start,duration,frames,url,site,licence,author[,note]
  - src       path of the downloaded video
  - name      A1, A2, ... (train)  B1.. (val)  C1.. (test)  D1 (demo)
  - role      train | val | test | demo
  - start/duration  seconds to keep (empty = from 0 / until the end)
  - frames    how many frames to extract (empty = automatic: about one per 2 s, between 3 and 10; demo = none)
Safe to re-run after an interruption: finished clips are skipped, INCOMPLETE ones (a clip file that is not in the
log, shorter than logged, or with missing frames) are rebuilt - unless you already imported corrected labels for
them, in which case they are never touched. Rows that fail are reported at the end and do not stop the others.
"""
import argparse, csv, importlib.util, shutil, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
LOG_FIELDS = ["clip", "role", "source_file", "url", "site", "licence", "author", "start_s", "duration_s",
              "out_fps", "out_size", "date_added"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip_seconds(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return n / fps if n else 0.0


def log_rows(root):
    p = Path(root) / "docs" / "footage_sources.csv"
    return list(csv.DictReader(open(p, newline="", encoding="utf-8"))) if p.exists() else []


def logged_sources(root):
    """clip name -> source file name, from docs/footage_sources.csv (written by add_clip.py)."""
    return {r["clip"]: r["source_file"] for r in log_rows(root)}


def drop_log_rows(root, name):
    rows = [r for r in log_rows(root) if r["clip"] != name]
    p = Path(root) / "docs" / "footage_sources.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in LOG_FIELDS} for r in rows)


def n_images(clip_dir):
    d = Path(clip_dir) / "images"
    return len(list(d.glob("*.jpg"))) if d.exists() else 0


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--preannotate", default=None)
    ap.add_argument("--no-frames", action="store_true", help="only trim/log the videos")
    a = ap.parse_args(argv)
    add_clip, extract_frames = _load("add_clip"), _load("extract_frames")
    rows = [r for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8-sig"))
            if (r.get("name") or "").strip() and not r["name"].strip().startswith("#")]
    report, by_role = [], {}
    for r in rows:
        name, role = r["name"].strip(), (r.get("role") or "").strip().lower()
        out = Path(root) / "data" / "local" / "raw_clips" / f"{name}.mp4"
        clip_dir = Path(root) / "data" / "local" / name
        note, n_wanted, present = [], 0, 0
        try:
            src_name = Path(r["src"].strip()).name
            if out.exists():
                logged = {x["clip"]: x for x in log_rows(root)}.get(name)
                if logged and logged["source_file"] != src_name:
                    raise SystemExit(f"name {name} is already used by '{logged['source_file']}', but this row says "
                                     f"'{src_name}'. Give this row a new, unused name.")
                complete = logged is not None and abs(clip_seconds(out) - float(logged["duration_s"] or 0)) <= 0.75
                if complete:
                    note.append("clip exists")
                else:
                    out.unlink()
                    drop_log_rows(root, name)
                    note.append("rebuilt incomplete clip")
            if not out.exists():
                args = ["--src", r["src"].strip(), "--name", name, "--role", role]
                for key in ("start", "duration"):
                    if (r.get(key) or "").strip():
                        args += [f"--{key}", r[key].strip()]
                for key in ("url", "site", "licence", "author"):
                    args += [f"--{key}", (r.get(key) or "").strip()]
                add_clip.main(args, root=root)
            secs = clip_seconds(out)
            n_wanted = 0 if (role == "demo" or a.no_frames) else int((r.get("frames") or "").strip() or max(3, min(10, round(secs / 2))))
            if n_wanted:
                present = n_images(clip_dir)
                corrected = (clip_dir / "labels_prelabel").exists()          # created when you import CVAT labels
                if present != n_wanted:
                    if corrected:
                        note.append(f"frames kept: {present} present vs {n_wanted} wanted, but corrected labels exist")
                    else:
                        for sub in ("images", "labels"):
                            shutil.rmtree(clip_dir / sub, ignore_errors=True)
                        extract_frames.main(["--clip", name, "--count", str(n_wanted)]
                                            + (["--preannotate", a.preannotate] if a.preannotate else []), root=root)
                        present = n_images(clip_dir)
                        note.append("frames extracted")
            report.append((name, role, secs, present if n_wanted else 0, "; ".join(note) or "ok"))
            by_role.setdefault(role, []).append(name)
        except SystemExit as e:
            report.append((name, role, 0.0, 0, f"FAILED: {e}"))
    print(f"\n{'clip':<8}{'role':<7}{'sec':>6}{'frames':>8}  status")
    for name, role, secs, n, st in report:
        print(f"{name:<8}{role:<7}{secs:>6.1f}{n:>8}  {st}")
    tot = {k: sum(r[3] for r in report if r[1] == k) for k in ("train", "val", "test", "demo")}
    print("frames per role:", tot, " total:", sum(tot.values()))
    if any(st.startswith("FAILED") for *_, st in report):
        print("[warn] fix the FAILED rows (usually a wrong src path) and run the same command again")
    tv = by_role.get("val", []) + by_role.get("test", [])
    if by_role.get("train"):
        print("\nnext: python scripts\\cvat_tools.py export --clips " + " ".join(by_role["train"]) + " --name train")
    if tv:
        print("      python scripts\\cvat_tools.py export --clips " + " ".join(tv) + " --name valtest")


if __name__ == "__main__":
    main()
