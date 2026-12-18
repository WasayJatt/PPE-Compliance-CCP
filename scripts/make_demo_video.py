"""Render the ~95 s demo video outputs/demo/PPE_Compliance_Demo_2min.mp4 (1280x720, 25 fps) from REAL outputs:
patched D1 pipeline video, a C1 pipeline run, low-light vs CLAHE side-by-side detections, face-blurred alert
snapshots, and a benchmark card built from outputs/benchmarks/*.json."""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from pipeline.privacy import clahe_enhance
W, H, FPS = 1280, 720, 25
OUT = ROOT / "outputs/demo"; OUT.mkdir(parents=True, exist_ok=True)
RAW = OUT / "_demo_mp4v.mp4"

def card(lines, sub=None, secs=3.0, color=(30, 30, 30)):
    im = np.full((H, W, 3), color, np.uint8)
    y = 250 if len(lines) < 3 else 160
    for i, l in enumerate(lines):
        s = 1.6 if i == 0 else 0.9
        (tw, th), _ = cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        cv2.putText(im, l, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 3 if i == 0 else 2, cv2.LINE_AA)
        y += int(th * 2.2)
    if sub:
        cv2.putText(im, sub, (40, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
    return [im] * int(secs * FPS)

def caption(fr, text):
    cv2.rectangle(fr, (0, H - 44), (W, H), (0, 0, 0), -1)
    cv2.putText(fr, text, (16, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return fr

def clip_frames(path, text, max_s=None):
    cap = cv2.VideoCapture(str(path)); n = 0
    while True:
        ok, f = cap.read()
        if not ok or (max_s and n >= max_s * FPS): break
        n += 1; yield caption(cv2.resize(f, (W, H)), text)
    cap.release()

def low_light(im):
    return np.clip((im.astype(np.float32) / 255.0) ** 2.4 * 0.45 * 255, 0, 255).astype(np.uint8)

def draw_dets(im, model, thr):
    r = model.predict(im, imgsz=640, conf=min(thr.values()), half=True, device=0, verbose=False)[0]
    col = {"person": (60, 200, 60), "helmet": (255, 200, 0), "no_helmet": (0, 0, 255), "vest": (0, 255, 255), "no_vest": (0, 0, 200)}
    n = 0
    for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        nm = model.names[int(k)]
        if c < thr.get(nm, 0.3): continue
        x1, y1, x2, y2 = map(int, b); cv2.rectangle(im, (x1, y1), (x2, y2), col.get(nm, (255, 255, 255)), 3)
        n += nm == "person"
    return im, n

def main():
    from pipeline.detector import load_model, load_thresholds
    c1 = OUT / "c1_run" / "C1_annotated.mp4"
    if not c1.exists():
        subprocess.run([sys.executable, "-m", "pipeline.run", "--source", "data/local/raw_clips/C1.mp4", "--weights",
                        "runs/rtdetr_l/weights/best.pt", "--thresholds", "configs/thresholds_rtdetr_l.json", "--zone",
                        "configs/zones/C1_full.json", "--out", str(c1), "--name", "c1_demo", "--outdir", str(OUT / "c1_run")],
                       cwd=ROOT, check=False)
    w = cv2.VideoWriter(str(RAW), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    put = lambda frames: [w.write(f) for f in frames]
    put(card(["Real-Time PPE Compliance Monitoring", "Wasay & Atif  -  Computer Vision CCP",
              "RT-DETR-L + ByteTrack + box-overlap association + 3 s danger-zone alerts"], "All processing local on RTX 3080 laptop", 5))
    put(card(["1. Live pipeline on site footage (D1)", "danger zone (red), tracking IDs, H/V state, dwell timer, alerts"], secs=3))
    for f in clip_frames(ROOT / "outputs/d1_final/D1_annotated.mp4", "D1: patched pipeline - confirmed violations only, 3 s dwell, one alert per worker"): w.write(f)
    put(card(["2. Second scene (C1)", "crowded site, small distant workers"], secs=3))
    for f in clip_frames(c1, "C1: tracking + PPE association on a held-out test clip", 10): w.write(f)
    put(card(["3. Robustness: low light vs CLAHE", "left: synthetic dusk (gamma 2.4, x0.45)  |  right: + LAB CLAHE"], secs=3))
    model = load_model(ROOT / "runs/rtdetr_l/weights/best.pt"); thr = load_thresholds(ROOT / "configs/thresholds_rtdetr_l.json")
    cap = cv2.VideoCapture(str(ROOT / "data/local/raw_clips/D1.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    for i in range(20 * FPS):
        ok, f = cap.read()
        if not ok: break
        if i % 2:
            w.write(last); continue
        dark = low_light(f); enh = clahe_enhance(dark)
        a, na = draw_dets(dark.copy(), model, thr); b, nb = draw_dets(enh.copy(), model, thr)
        half = lambda im: cv2.resize(im, (W // 2, H // 2))
        fr = np.zeros((H, W, 3), np.uint8); fr[H // 4:H // 4 + H // 2, :W // 2] = half(a); fr[H // 4:H // 4 + H // 2, W // 2:] = half(b)
        cv2.putText(fr, f"Low light: {na} persons", (20, H // 4 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(fr, f"Low light + CLAHE: {nb} persons", (W // 2 + 20, H // 4 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        last = caption(fr, "Same frames, same model - CLAHE adds ~13 ms per 1080p frame"); w.write(last)
    cap.release()
    put(card(["4. Privacy by design", "face/head region blurred BEFORE any snapshot is saved"], secs=3))
    snaps = sorted((ROOT / "outputs/d1_final/snapshots/d1_final").glob("*.jpg"))[:12]
    g = np.full((H, W, 3), 25, np.uint8)
    for i, p in enumerate(snaps):
        im = cv2.imread(str(p)); r, c = divmod(i, 6); cw, ch = W // 6, (H - 60) // 2
        s = min(cw / im.shape[1], ch / im.shape[0]); im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
        g[r * ch + 10:r * ch + 10 + im.shape[0], c * cw:c * cw + im.shape[1]] = im
    put([caption(g.copy(), f"{len(snaps)} face-blurred alert snapshots from D1 (stored on disk exactly like this)")] * (10 * FPS))
    lines = ["5. Measured results (RTX 3080 Laptop)"]
    try:
        d = json.loads((ROOT / "outputs/d1_final/tables/latency_d1_final.json").read_text())
        lines.append(f"D1 pipeline: {d['end_to_end_fps_no_render']:.1f} FPS headless, {d['n_alerts']} alerts, {d['unique_track_ids']} track IDs")
    except Exception: pass
    try:
        s = json.loads((ROOT / "outputs/benchmarks/scaling_benchmark.json").read_text())["results"]
        lines.append("Streams 1/2/4 per-stream FPS  RT-DETR: " + "/".join(str(r["per_stream_fps"]) for r in s["rtdetr_l_640"]) +
                     "   YOLO11m: " + "/".join(str(r["per_stream_fps"]) for r in s["yolo11m_640"]))
    except Exception: pass
    try:
        o = json.loads((ROOT / "outputs/benchmarks/optimization_benchmark.json").read_text())["variants"]
        for k in ("yolo11m_640_pt_fp16", "yolo11m_640_fp16_onnx_ort_gpu"):
            if k in o and "fps_model" in o[k]["speed"]:
                lines.append(f"{k}: {o[k]['speed']['fps_model']:.1f} model FPS")
    except Exception: pass
    put(card(lines, "Source: outputs/benchmarks/*.json", secs=10))
    w.release()
    final = OUT / "PPE_Compliance_Demo_2min.mp4"
    try:
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(RAW), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", str(final)], check=True)
        RAW.unlink(); codec = "h264"
    except Exception as e:
        os.replace(RAW, final); codec = f"mp4v ({e.__class__.__name__})"
    cap = cv2.VideoCapture(str(final)); n = int(cap.get(7)); cap.release()
    print(json.dumps({"video": str(final), "codec": codec, "frames": n, "seconds": n / FPS, "size_mb": round(final.stat().st_size / 1e6, 1)}))

if __name__ == "__main__":
    main()
