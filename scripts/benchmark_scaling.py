"""Multi-stream scaling: N = 1, 2, 4 simultaneous 1080p streams (D1, C1, C3, C4), headless, one process.
Per tick: decode one frame per stream -> ONE batched detector call (batch = N) -> per-stream ByteTrack +
association + violation logic. Output: outputs/benchmarks/scaling_benchmark.json"""
import json, os, sys, time
from pathlib import Path
import numpy as np, cv2, psutil, torch
os.environ["YOLO_AUTOINSTALL"] = "false"
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from pipeline.detector import load_model, load_thresholds
from pipeline.tracking import PersonTracker
from pipeline.associate import associate
from pipeline.violation import ViolationEngine
CLIPS = ["D1", "C1", "C3", "C4"]; TICKS = int(os.environ.get("TICKS", 150))

def gpu_used():
    try:
        import pynvml; pynvml.nvmlInit(); return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 1e6
    except Exception: return None

def bench(model, names, thr, n, imgsz=640):
    caps = [cv2.VideoCapture(str(ROOT / f"data/local/raw_clips/{CLIPS[i]}.mp4")) for i in range(n)]
    trk = [PersonTracker("bytetrack", 25.0) for _ in range(n)]
    eng = [ViolationEngine([(0, 0), (1920, 0), (1920, 1080), (0, 1080)], "full") for _ in range(n)]
    proc = psutil.Process(); peak_rss = proc.memory_info().rss; peak_gpu = gpu_used() or 0
    torch.cuda.reset_peak_memory_stats(); mc = min(thr.values())
    st = {"decode": 0.0, "detect": 0.0, "track_logic": 0.0}; ticks = 0
    for k in range(TICKS + 10):
        if k == 10:
            torch.cuda.synchronize(); t_start = time.perf_counter(); st = {s: 0.0 for s in st}
        t0 = time.perf_counter(); frames = []
        for c in caps:
            ok, f = c.read()
            if not ok:
                c.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, f = c.read()
            frames.append(f)
        t1 = time.perf_counter()
        rs = model.predict(frames, imgsz=imgsz, conf=mc, half=True, device=0, verbose=False)
        t2 = time.perf_counter()
        for i, r in enumerate(rs):
            b = r.boxes; xy = b.xyxy.cpu().numpy(); cf = b.conf.cpu().numpy(); nm = [names[int(j)] for j in b.cls.cpu().numpy()]
            keep = [c >= thr.get(x, mc) for x, c in zip(nm, cf)]
            xy, cf, nm = xy[keep], cf[keep], np.array(nm, dtype=object)[keep]
            tr = trk[i].update(xy[nm == "person"], cf[nm == "person"], frames[i])
            ppe = {c: (xy[nm == c], cf[nm == c]) for c in ("helmet", "no_helmet", "vest", "no_vest")}
            asc = associate(tr[:, :4], ppe)
            eng[i].update((k) / 25.0, [{"track_id": int(r_[4]), "bbox": [float(v) for v in r_[:4]], **a} for r_, a in zip(tr, asc)])
        t3 = time.perf_counter()
        if k >= 10:
            st["decode"] += t1 - t0; st["detect"] += t2 - t1; st["track_logic"] += t3 - t2; ticks += 1
        if k % 10 == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss); peak_gpu = max(peak_gpu, gpu_used() or 0)
    torch.cuda.synchronize(); wall = time.perf_counter() - t_start
    for c in caps: c.release()
    per = ticks / wall
    return {"streams": n, "clips": CLIPS[:n], "ticks": ticks, "per_stream_fps": round(per, 2), "aggregate_fps": round(per * n, 2),
            "ms_per_tick": {s: round(1000 * v / ticks, 2) for s, v in st.items()}, "ms_per_tick_total": round(1000 * wall / ticks, 2),
            "peak_ram_gb": round(peak_rss / 1e9, 3), "torch_peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "gpu_device_used_peak_mb": round(peak_gpu, 1), "meets_15fps_per_stream": per >= 15}

def main():
    res = {}
    for key, w, thr, sz in (("rtdetr_l_640", "runs/rtdetr_l/weights/best.pt", "configs/thresholds_rtdetr_l.json", 640),
                            ("yolo11m_640", "runs/yolo11m/weights/best.pt", "configs/thresholds_yolo11m.json", 640)):
        m = load_model(ROOT / w); names = m.names; t = load_thresholds(ROOT / thr)
        res[key] = [bench(m, names, t, n, sz) for n in (1, 2, 4)]
        for r in res[key]: print(key, r["streams"], r["per_stream_fps"], r["aggregate_fps"], flush=True)
        ok = [r for r in res[key] if r["meets_15fps_per_stream"]]
        res[key + "_max_streams_at_15fps_measured"] = max((r["streams"] for r in ok), default=0)
        del m; torch.cuda.empty_cache()
    out = {"method": "single process, batched inference per tick (batch = number of streams), PyTorch FP16, headless",
           "gpu": torch.cuda.get_device_name(0), "cpu": "i9-11900H", "results": res}
    p = ROOT / "outputs/benchmarks/scaling_benchmark.json"; p.write_text(json.dumps(out, indent=2), encoding="utf-8"); print("WROTE", p)

if __name__ == "__main__":
    main()
