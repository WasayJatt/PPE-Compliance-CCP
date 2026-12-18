"""ONNX optimisation benchmark on test_public (60 images, batch 1). Exports to weights/optimized/, then runs
scripts/evaluate.py (accuracy, unfiltered + --min-gt-frac 0.015) and scripts/benchmark_fps.py (speed) per variant,
recording child-process peak RAM and GPU memory delta. Output: outputs/benchmarks/optimization_benchmark.json"""
import json, os, shutil, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import psutil
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OPT = ROOT / "weights" / "optimized"; OPT.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs" / "benchmarks"; OUT.mkdir(parents=True, exist_ok=True)
SPLIT = ROOT / "data/processed/lists/test_public.txt"
ENV = dict(os.environ, YOLO_AUTOINSTALL="false")

def gpu_used():
    try:
        import pynvml; pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e6
    except Exception:
        return None

def run(cmd, env):
    base, peak_rss, peak_gpu = gpu_used(), 0, 0
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    def poll():
        nonlocal peak_rss, peak_gpu
        while p.poll() is None:
            try:
                peak_rss = max(peak_rss, psutil.Process(p.pid).memory_info().rss)
            except Exception: pass
            g = gpu_used(); peak_gpu = max(peak_gpu, g or 0); time.sleep(0.2)
    th = threading.Thread(target=poll, daemon=True); th.start()
    out = p.communicate()[0]; th.join(1)
    return out, p.returncode, peak_rss / 1e6, (peak_gpu - base) if base else None

def export(pt, imgsz, half, tag):
    dst = OPT / f"{tag}.onnx"
    if dst.exists(): return dst, "cached"
    code = (f"from ultralytics import YOLO, RTDETR; M = RTDETR if 'rtdetr' in r'{pt}' else YOLO; "
            f"print(M(r'{pt}').export(format='onnx', imgsz={imgsz}, half={half}, device=0, dynamic=False, simplify=True))")
    out, rc, _, _ = run([PY, "-c", code], ENV)
    out = out or ""
    src = Path(pt).with_suffix(".onnx")
    if rc == 0 and src.exists():
        shutil.move(str(src), dst); return dst, "ok"
    return None, out[-1500:]

def evaluate(w, imgsz, thr, name, device, extra):
    env = dict(ENV, CCP_DEVICE=str(device)); res = {}
    for frac in (0.0, 0.015):
        cmd = [PY, "scripts/evaluate.py", "--weights", str(w), "--split", str(SPLIT), "--imgsz", str(imgsz),
               "--thresholds", thr, "--name", name, "--min-gt-frac", str(frac), "--workers", "0"] + extra
        out, rc, rss, gpu = run(cmd, env)
        j = ROOT / "outputs/tables" / (f"eval_{name}_test_public" + ("_f0.015" if frac else "") + ".json")
        if rc != 0 or not j.exists():
            res[f"error_{frac}"] = out[-800:]; continue
        d = json.loads(j.read_text()); pc = d["per_class"]; key = "unfiltered" if not frac else "min_gt_frac_0.015"
        res[key] = {"map50": d["map50"], "map50_95": d["map5095"],
                    "recall": {c: pc[c]["recall"] for c in pc}, "precision": {c: pc[c]["precision"] for c in pc}}
    return res

def speed(w, imgsz, name, device, extra):
    env = dict(ENV, CCP_DEVICE=str(device))
    n = "60" if device == "cpu" else "200"
    out, rc, rss, gpu = run([PY, "scripts/benchmark_fps.py", "--weights", str(w), "--images", str(SPLIT), "--imgsz",
                             str(imgsz), "--n", n, "--warmup", "10", "--name", name] + extra, env)
    try:
        d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except Exception:
        return {"error": out[-800:]}
    return {"ms_pre": d["ms_pre"], "ms_inf": d["ms_inf"], "ms_post": d["ms_post"], "fps_model": d["fps_model"],
            "fps_wall": d["fps_wall_incl_python"], "peak_ram_mb": round(rss, 1),
            "gpu_mem_delta_mb": round(gpu, 1) if gpu else None, "torch_peak_vram_mb": d.get("peak_vram_mb")}

def main():
    t0 = time.time()
    Y = ROOT / "runs/yolo11m/weights/best.pt"; Y9 = ROOT / "runs/yolo11m_960/weights/best.pt"; R = ROOT / "runs/rtdetr_l/weights/best.pt"
    TY, TY9, TR = "configs/thresholds_yolo11m.json", "configs/thresholds_yolo11m_960.json", "configs/thresholds_rtdetr_l.json"
    exports = {}
    for pt, sz, half, tag in ((Y, 640, False, "yolo11m_640_fp32"), (Y, 640, True, "yolo11m_640_fp16"),
                              (Y9, 960, True, "yolo11m_960_fp16"), (R, 640, True, "rtdetr_l_640_fp16")):
        try:
            p, st = export(pt, sz, half, tag)
        except Exception:
            p, st = None, traceback.format_exc()[-800:]
        exports[tag] = {"path": str(p) if p else None, "status": "ok" if p else "export_failed", "detail": st if not p else None,
                        "size_mb": round(p.stat().st_size / 1e6, 2) if p else None}
        print("export", tag, exports[tag]["status"], flush=True)
    V = [("yolo11m_640_pt_fp32", Y, 640, TY, 0, ["--no-half"]), ("yolo11m_640_pt_fp16", Y, 640, TY, 0, []),
         ("yolo11m_960_pt_fp16", Y9, 960, TY9, 0, []), ("rtdetr_l_640_pt_fp16", R, 640, TR, 0, [])]
    for tag, sz, thr in (("yolo11m_640_fp32", 640, TY), ("yolo11m_640_fp16", 640, TY), ("yolo11m_960_fp16", 960, TY9),
                         ("rtdetr_l_640_fp16", 640, TR)):
        if exports[tag]["path"]:
            V.append((f"{tag}_onnx_ort_gpu", Path(exports[tag]["path"]), sz, thr, 0, []))
    if exports["yolo11m_640_fp32"]["path"]:
        V.append(("yolo11m_640_fp32_onnx_ort_cpu", Path(exports["yolo11m_640_fp32"]["path"]), 640, TY, "cpu", []))
    prev = {}
    pj = OUT / "optimization_benchmark.json"
    if pj.exists():
        for k, r in json.loads(pj.read_text()).get("variants", {}).items():
            if "unfiltered" in r.get("accuracy", {}) and "error" not in r.get("speed", {"error": 1}):
                prev[k] = r
    results = dict(prev)
    todo = [v for v in V if v[0] not in prev]
    with ThreadPoolExecutor(3) as ex:
        futs = {v[0]: ex.submit(evaluate, v[1], v[2], v[3], v[0], v[4], v[5]) for v in todo}
        for k, f in futs.items():
            results[k] = {"accuracy": f.result()}; print("eval done", k, flush=True)
    for name, w, sz, thr, dev, extra in todo:
        results[name].update({"weights": str(w), "imgsz": sz, "device": "cuda:0 RTX 3080 Laptop" if dev == 0 else "cpu i9-11900H",
                              "size_mb": round(Path(w).stat().st_size / 1e6, 2), "thresholds": thr,
                              "speed": speed(w, sz, name, dev, extra)})
        print("speed done", name, flush=True)
    base = results["yolo11m_640_pt_fp16"]["accuracy"].get("unfiltered", {}).get("recall", {}).get("no_helmet")
    for k, r in results.items():
        nh = r["accuracy"].get("unfiltered", {}).get("recall", {}).get("no_helmet")
        r["no_helmet_recall_drop_pts_vs_pt_fp16_same_family"] = None
        fam = "yolo11m_640" if k.startswith("yolo11m_640") else k.split("_onnx")[0].replace("_fp16", "").replace("_pt", "")
        ref = {"yolo11m_640": "yolo11m_640_pt_fp16", "yolo11m_960": "yolo11m_960_pt_fp16", "rtdetr_l_640": "rtdetr_l_640_pt_fp16"}.get(fam)
        if ref and nh is not None and ref in results:
            rn = results[ref]["accuracy"].get("unfiltered", {}).get("recall", {}).get("no_helmet")
            if rn is not None:
                r["no_helmet_recall_drop_pts_vs_pt_fp16_same_family"] = round(100 * (rn - nh), 2)
    import torch, ultralytics
    try:
        import onnxruntime; ortv, prov = onnxruntime.__version__, onnxruntime.get_available_providers()
    except Exception as e:
        ortv, prov = None, repr(e)
    out = {"split": "test_public (60 images)", "batch": 1, "seed": 0,
           "env": {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "onnxruntime": ortv, "providers": prov},
           "exports": exports, "variants": results, "wall_minutes": round((time.time() - t0) / 60, 1)}
    (OUT / "optimization_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", OUT / "optimization_benchmark.json")

if __name__ == "__main__":
    main()
