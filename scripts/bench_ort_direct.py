"""Direct ONNX Runtime latency check (inference only, batch 1): verifies which execution provider is really used.
Writes outputs/benchmarks/ort_direct_benchmark.json"""
import json, time
from pathlib import Path
import numpy as np, onnxruntime as ort
ROOT = Path(__file__).resolve().parents[1]
try:
    ort.preload_dlls()
except Exception as e:
    print("preload_dlls:", e)
res = {}
for name, sz in (("yolo11m_640_fp32", 640), ("yolo11m_640_fp16", 640), ("yolo11m_960_fp16", 960), ("rtdetr_l_640_fp16", 640)):
    p = ROOT / "weights/optimized" / f"{name}.onnx"
    for prov in (["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]):
        key = f"{name}_{'cuda' if 'CUDA' in prov[0] else 'cpu'}"
        try:
            s = ort.InferenceSession(str(p), providers=prov)
            inp = s.get_inputs()[0]; dt = np.float16 if "float16" in inp.type else np.float32
            x = np.random.default_rng(42).random((1, 3, sz, sz)).astype(dt)
            n = 100 if "CUDA" in prov[0] else 20
            for _ in range(10): s.run(None, {inp.name: x})
            t = time.perf_counter()
            for _ in range(n): s.run(None, {inp.name: x})
            ms = 1000 * (time.perf_counter() - t) / n
            res[key] = {"providers_used": s.get_providers(), "input_dtype": inp.type, "ms_inference": round(ms, 2), "fps_inference": round(1000 / ms, 1)}
        except Exception as e:
            res[key] = {"error": repr(e)[:300]}
        print(key, res[key], flush=True)
(ROOT / "outputs/benchmarks/ort_direct_benchmark.json").write_text(json.dumps({"ort": ort.__version__, "results": res}, indent=2), encoding="utf-8")
