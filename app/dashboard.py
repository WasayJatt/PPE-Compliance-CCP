"""Local PPE-compliance dashboard (Streamlit). Run: run_demo.bat  (or: streamlit run app/dashboard.py)
Everything runs locally; stored alert snapshots are ALWAYS face/head-blurred."""
import json, os, sys, tempfile, time
from datetime import datetime
from pathlib import Path
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd, streamlit as st

st.set_page_config(page_title="PPE Compliance Monitor", layout="wide")
MODELS = {"RT-DETR-L (640)": ("runs/rtdetr_l/weights/best.pt", "configs/thresholds_rtdetr_l.json"),
          "YOLO11m (640)": ("runs/yolo11m/weights/best.pt", "configs/thresholds_yolo11m.json")}
CLIPS = {"D1.mp4 (demo)": ("data/local/raw_clips/D1.mp4", "configs/zones/D1.json"),
         "D1_lowlight.mp4 (low-light demo)": ("data/local/raw_clips/D1_lowlight.mp4", "configs/zones/D1.json"),
         "D1_night_noisy.mp4 (night + sensor noise)": ("data/local/raw_clips/D1_night_noisy.mp4", "configs/zones/D1.json"),
         "C1.mp4": ("data/local/raw_clips/C1.mp4", None),
         "C1_lowlight.mp4 (low-light)": ("data/local/raw_clips/C1_lowlight.mp4", None),
         "C3.mp4": ("data/local/raw_clips/C3.mp4", None)}
SNAP = ROOT / "outputs" / "dashboard_snapshots"


@st.cache_resource(show_spinner="Loading detector...")
def get_detector(key, floor):
    from pipeline.detector import Detector, load_thresholds
    w, t = MODELS[key]
    thr = load_thresholds(ROOT / t)
    thr = {k: max(v, floor) for k, v in thr.items()}
    for k in ("helmet", "vest"):
        thr[k] = min(thr[k], max(0.35, floor))
    return Detector(ROOT / w, imgsz=640, thresholds=thr)


def enhance_lowlight(img):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    mean_l = float(l.mean())
    if mean_l < 85.0:
        gamma = max(0.35, min(1.0, (mean_l + 10.0) / 115.0))
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        l = cv2.LUT(l, lut)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def zone_for(path, zfile, W, H):
    from pipeline.run import load_zone
    if zfile and (ROOT / zfile).exists():
        return load_zone(ROOT / zfile, W, H)
    return "full_frame", [(0, 0), (W, 0), (W, H), (0, H)]


st.title("Real-Time PPE Compliance Monitoring")
st.info("Privacy & retention: processing is 100 % local, no raw video leaves the site. Only face-blurred alert "
        "snapshots and alert records are stored, kept 30 days, visible to the site safety officer only. "
        "The system is for protecting workers, not for punishment.")
tab_live, tab_bench = st.tabs(["Live Demo", "Benchmarks & Analytics"])

with tab_live:
    c1, c2, c3 = st.columns(3)
    clip = c1.selectbox("Video", list(CLIPS) + ["Upload..."])
    model_key = c2.selectbox("Model", list(MODELS))
    floor = c3.slider("Confidence floor", 0.05, 0.9, 0.15, 0.05)
    c4, c5, c6, c7, c8 = st.columns(5)
    dwell = c4.slider("Dwell threshold (s)", 1.0, 10.0, 3.0, 0.5)
    use_clahe = c5.toggle("CLAHE low-light enhancement", False)
    use_denoise = c6.toggle("Auto-denoise (noisy/hazy)", False)
    blur_live = c7.toggle("Blur faces in live view", True)
    max_s = c8.slider("Seconds to process", 5, 60, 20, 5)
    up = st.file_uploader("Upload video", type=["mp4", "avi", "mov"]) if clip == "Upload..." else None
    if st.button("Start", type="primary"):
        try:
            from pipeline.tracking import PersonTracker
            from pipeline.associate import associate
            from pipeline.violation import ViolationEngine, EngineConfig
            from pipeline.run import draw
            import importlib, pipeline.privacy as _priv; importlib.reload(_priv)
            from pipeline.privacy import blur_faces, clahe_enhance, auto_denoise_frame
            if up is not None:
                tmp = Path(tempfile.mkdtemp()) / up.name; tmp.write_bytes(up.read()); src, zf = str(tmp), None
            elif clip in CLIPS:
                src, zf = str(ROOT / CLIPS[clip][0]), CLIPS[clip][1]
            else:
                st.warning("Upload a video first."); st.stop()
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                st.error(f"Cannot open {src}"); st.stop()
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            W, H = int(cap.get(3)), int(cap.get(4))
            zname, poly = zone_for(src, zf, W, H)
            det = get_detector(model_key, floor)
            trk = PersonTracker("bytetrack", fps)
            eng = ViolationEngine(poly, zname, EngineConfig(min_duration_s=dwell))
            view, hud = st.empty(), st.empty()
            log_box = st.empty()
            alerts, n = [], 0
            run_dir = SNAP / datetime.now().strftime("%Y%m%d_%H%M%S"); run_dir.mkdir(parents=True, exist_ok=True)
            t_start = time.perf_counter()
            while n < int(max_s * fps):
                ok, frame = cap.read()
                if not ok:
                    break
                if use_denoise:
                    frame = auto_denoise_frame(frame, sigma_thresh=5.0)
                if use_clahe:
                    frame = enhance_lowlight(frame)
                t = n / fps
                d = det(frame)
                pb, pc = d.get("person")
                tracks = trk.update(pb, pc, frame)
                asc = associate(tracks[:, :4], {k: d.get(k) for k in ("helmet", "no_helmet", "vest", "no_vest")})
                people = [{"track_id": int(r[4]), "bbox": [float(v) for v in r[:4]], **a} for r, a in zip(tracks, asc)]
                for al in eng.update(t, people):
                    x1, y1, x2, y2 = [int(v) for v in al["bbox"]]
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    crop, _ = blur_faces(crop, [[0, 0, x2 - x1, y2 - y1]])
                    p = run_dir / f"alert{al['alert_id']:03d}_{al['type']}_id{al['track_id']}.jpg"
                    cv2.imwrite(str(p), crop)
                    alerts.append({"time_s": al["time_s"], "zone": al["zone"], "track_id": al["track_id"],
                                   "type": al["type"], "duration_s": al["duration_s"], "snapshot": str(p)})
                vis = draw(frame.copy(), poly, tracks, asc, eng, t, [], eng.n_alerts)
                if blur_live:
                    vis, _ = blur_faces(vis, [r[:4] for r in tracks], use_cascade=False)
                n += 1
                viol = sum(1 for r in tracks if any(eng.display(int(r[4]), t)[k]["on"] for k in ("no_helmet", "no_vest")))
                act = len(tracks)
                fps_now = n / (time.perf_counter() - t_start)
                hud.markdown(f"**Active workers:** {act} | **Compliant:** {act - viol} | **Violating:** {viol} | "
                             f"**Compliance:** {100 * (act - viol) / max(act, 1):.0f}% | **Alerts:** {len(alerts)} | **FPS:** {fps_now:.1f}")
                if n % 2 == 0:
                    view.image(cv2.cvtColor(cv2.resize(vis, (960, int(960 * H / W))), cv2.COLOR_BGR2RGB))
                if alerts:
                    log_box.dataframe(pd.DataFrame(alerts).drop(columns=["snapshot"]), use_container_width=True)
            cap.release()
            st.success(f"Processed {n} frames at {n / (time.perf_counter() - t_start):.1f} FPS, {len(alerts)} alerts.")
            if alerts:
                df = pd.DataFrame(alerts)
                st.download_button("Download alert log (CSV)", df.to_csv(index=False), "alerts.csv", "text/csv")
                st.subheader("Face-blurred alert snapshots")
                cols = st.columns(6)
                for i, a in enumerate(alerts[:24]):
                    cols[i % 6].image(a["snapshot"], caption=f"#{i + 1} {a['type']} ID{a['track_id']} t={a['time_s']}s")
        except Exception as e:
            st.error(f"Demo stopped: {e}")

with tab_bench:
    B = ROOT / "outputs" / "benchmarks"
    files = sorted(B.glob("*.json")) + sorted((ROOT / "outputs" / "d1_final").glob("metrics.json"))
    if not files:
        st.warning("No benchmark files yet.")
    for f in files:
        with st.expander(f.name, expanded=False):
            try:
                st.json(json.loads(f.read_text(encoding="utf-8")))
            except Exception as e:
                st.error(str(e))
    cmp = ROOT / "outputs" / "tables" / "comparison_test_public.csv"
    if cmp.exists():
        st.subheader("Detector comparison (test_public)")
        st.dataframe(pd.read_csv(cmp), use_container_width=True)
