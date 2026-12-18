"""End-to-end pipeline: video -> detect -> track persons -> associate PPE -> violation logic -> alerts + overlay video.

  python -m pipeline.run --source data/local/clipD.mp4 --weights runs/yolo11m/weights/best.pt \
         --zone configs/zone.json --out outputs/videos/demo.mp4 --name demo

Outputs: overlay video, outputs/alerts/<name>.jsonl, snapshots in outputs/snapshots/<name>/,
per-stage latency in outputs/tables/latency_<name>.json.
Privacy: every snapshot is face/head-blurred (pipeline/privacy.py) BEFORE it is written to disk.
"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from pipeline.associate import associate
from pipeline.violation import ViolationEngine, EngineConfig
from pipeline.privacy import blur_faces, clahe_enhance, auto_denoise_frame, purge_expired_snapshots

GREEN, ORANGE, RED, WHITE, BLACK = (60, 200, 60), (0, 165, 255), (40, 40, 230), (255, 255, 255), (0, 0, 0)
PPE = ["helmet", "no_helmet", "vest", "no_vest"]


def load_zone(path, frame_w, frame_h):
    z = json.loads(Path(path).read_text(encoding="utf-8"))
    rw, rh = z.get("ref_resolution", [frame_w, frame_h])
    poly = [(x * frame_w / rw, y * frame_h / rh) for x, y in z["polygon"]]
    return z.get("name", "zone"), poly


def _label(a, disp, tid, t):
    h = {"helmet": "OK", "no_helmet": "NO"}.get(a["helmet_state"], "?")
    v = {"vest": "OK", "no_vest": "NO"}.get(a["vest_state"], "?")
    txt = f"ID{tid} H:{h} V:{v}"
    el = max(disp["no_helmet"]["elapsed"], disp["no_vest"]["elapsed"])
    if el > 0:
        txt += f" {el:.1f}s"
    return txt


def draw(frame, poly, tracks, assoc, engine, t, banners, n_alerts):
    ov = frame.copy()
    pts = np.array(poly, np.int32)
    cv2.fillPoly(ov, [pts], (0, 0, 200))
    frame = cv2.addWeighted(ov, 0.15, frame, 0.85, 0)
    cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
    for row, a in zip(tracks, assoc):
        x1, y1, x2, y2, tid = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        d = engine.display(tid, t)
        alerted = d["no_helmet"]["alerted"] or d["no_vest"]["alerted"]
        running = d["no_helmet"]["elapsed"] > 0 or d["no_vest"]["elapsed"] > 0
        col = RED if alerted else ORANGE if running else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        txt = _label(a, d, tid, t)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(frame, txt, (x1 + 3, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), BLACK, -1)
    cv2.putText(frame, f"t={t:6.2f}s  persons={len(tracks)}  alerts={n_alerts}", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    y = 52
    for text, until in banners:
        if t <= until:
            cv2.rectangle(frame, (0, y - 20), (frame.shape[1], y + 8), RED, -1)
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
            y += 32
    return frame


def run_pipeline(source, detector, tracker, engine, poly, out_video=None, name="run", pose=None,
                 outdir=ROOT / "outputs", save_snapshots=True, show=False, max_frames=None, clahe=False, auto_denoise=False, retention_days=30):
    import psutil
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss
    track_ids = set()
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    outdir = Path(outdir)
    (outdir / "alerts").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    snap_dir = outdir / "snapshots" / name
    purged_expired = 0
    if save_snapshots:
        snap_dir.mkdir(parents=True, exist_ok=True)
        if retention_days is not None:
            purged_expired = purge_expired_snapshots(snap_dir, retention_days=retention_days)
    writer = None
    if out_video:
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not writer.isOpened():
            print("[warn] could not open video writer; continuing without video")
            writer = None
    alerts_f = open(outdir / "alerts" / f"{name}.jsonl", "w", encoding="utf-8")
    stage = {"decode": 0.0, "detect": 0.0, "track": 0.0, "logic": 0.0, "render": 0.0}
    all_alerts, banners, n = [], [], 0
    t_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        stage["decode"] += time.perf_counter() - t0
        if not ok or (max_frames and n >= max_frames):
            break
        t = n / fps
        t0 = time.perf_counter()
        if auto_denoise:
            frame = auto_denoise_frame(frame)
        if clahe:
            frame = clahe_enhance(frame)
        dets = detector(frame)
        t1 = time.perf_counter(); stage["detect"] += t1 - t0
        pb, pc = dets.get("person")
        tracks = tracker.update(pb, pc, frame)
        t2 = time.perf_counter(); stage["track"] += t2 - t1
        track_ids.update(int(r[4]) for r in tracks)
        if n % 25 == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss)
        ppe = {k: dets.get(k) for k in PPE}
        regions = pose(frame, tracks[:, :4]) if (pose is not None and len(tracks)) else None
        assoc = associate(tracks[:, :4], ppe, regions=regions)
        people = [{"track_id": int(r[4]), "bbox": [float(v) for v in r[:4]], **a} for r, a in zip(tracks, assoc)]
        new_alerts = engine.update(t, people)
        stage["logic"] += time.perf_counter() - t2
        t3 = time.perf_counter()
        for al in new_alerts:
            al["wall_time"] = datetime.now().isoformat(timespec="seconds")
            al["frame"] = n
            if save_snapshots:
                x1, y1, x2, y2 = [int(v) for v in al["bbox"]]
                px, py = int(0.2 * (x2 - x1)), int(0.2 * (y2 - y1))
                cx0, cy0 = max(0, x1 - px), max(0, y1 - py)
                crop = frame[cy0:min(H, y2 + py), cx0:min(W, x2 + px)]
                boxes_in_crop = [[r[0] - cx0, r[1] - cy0, r[2] - cx0, r[3] - cy0] for r in tracks]
                crop, _nb = blur_faces(crop, boxes_in_crop)
                al["face_blurred_regions"] = int(_nb)
                p = snap_dir / f"alert{al['alert_id']:03d}_{al['type']}_id{al['track_id']}.jpg"
                cv2.imwrite(str(p), crop)
                al["snapshot"] = str(p)
            alerts_f.write(json.dumps(al) + "\n"); alerts_f.flush()
            banners.append((f"ALERT #{al['alert_id']}: {al['type']}  ID{al['track_id']}  zone={al['zone']}", t + 2.5))
            all_alerts.append(al)
        if writer is not None or show:
            vis = draw(frame, poly, tracks, assoc, engine, t, banners, engine.n_alerts)
            if writer is not None:
                writer.write(vis)
            if show:
                cv2.imshow("PPE", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        stage["render"] += time.perf_counter() - t3
        n += 1
    total = time.perf_counter() - t_start
    cap.release(); alerts_f.close()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    ms = {k: 1000 * v / max(n, 1) for k, v in stage.items()}
    core = ms["decode"] + ms["detect"] + ms["track"] + ms["logic"]
    peak = {"rss_mb": proc.memory_info().rss / 1e6, "peak_rss_mb": max(peak_rss, proc.memory_info().rss) / 1e6,
            "unique_track_ids": len(track_ids)}
    try:
        import torch
        if torch.cuda.is_available():
            peak["gpu_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / 1e6
    except Exception:
        pass
    summary = {"name": name, "frames": n, "video_fps": fps, "resolution": [W, H],
               "ms_per_frame": ms, "end_to_end_fps_no_render": 1000.0 / core if core else 0.0,
               "end_to_end_fps_with_render": n / total if total else 0.0,
               "n_alerts": len(all_alerts), "suppressed_duplicates": len(engine.suppressed), "purged_expired_snapshots": purged_expired, **peak}
    (outdir / "tables" / f"latency_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, all_alerts


def main():
    from pipeline.detector import Detector, load_thresholds
    from pipeline.tracking import PersonTracker
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--zone", default=str(ROOT / "configs" / "zone.json"))
    ap.add_argument("--thresholds", default=str(ROOT / "configs" / "thresholds.json"))
    ap.add_argument("--out", default=None, help="overlay video path (mp4)")
    ap.add_argument("--name", default="run")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort"])
    ap.add_argument("--pose", default=None, help="e.g. yolo11s-pose.pt (bonus: keypoint-based association)")
    ap.add_argument("--min-duration", type=float, default=3.0)
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--outdir", default=str(ROOT / "outputs"))
    ap.add_argument("--compliant-conf", type=float, default=0.35, help="lower helmet/vest thresholds to at most this (favour compliance)")
    ap.add_argument("--min-violation-conf", type=float, default=0.45)
    ap.add_argument("--clahe", action="store_true", help="low-light CLAHE enhancement before detection")
    ap.add_argument("--auto-denoise", action="store_true")
    ap.add_argument("--retention-days", type=int, default=30)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.source)
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 25.0
    cap.release()
    zname, poly = load_zone(a.zone, W, H)
    thr = load_thresholds(a.thresholds)
    for k in ("helmet", "vest"):
        thr[k] = min(thr[k], a.compliant_conf)
    det = Detector(a.weights, imgsz=a.imgsz, half=not a.no_half, thresholds=thr)
    trk = PersonTracker(a.tracker, fps)
    pose = None
    if a.pose:
        from pipeline.pose import PoseRegions
        pose = PoseRegions(a.pose)
    eng = ViolationEngine(poly, zname, EngineConfig(min_duration_s=a.min_duration, min_violation_conf=a.min_violation_conf))
    summary, alerts = run_pipeline(a.source, det, trk, eng, poly, out_video=a.out, name=a.name, pose=pose,
                                   show=a.show, max_frames=a.max_frames, outdir=a.outdir, clahe=a.clahe, auto_denoise=a.auto_denoise, retention_days=a.retention_days)
    print(json.dumps(summary, indent=2))
    for al in alerts:
        print(f"ALERT #{al['alert_id']} {al['type']} track={al['track_id']} t={al['time_s']}s")


if __name__ == "__main__":
    main()
