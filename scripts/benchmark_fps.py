"""Model-only speed benchmark (same GPU for every model): pre-process / inference / post-process ms, FPS, VRAM.

  python scripts/benchmark_fps.py --weights runs/yolo11m/weights/best.pt --images data/processed/lists/test_all.txt
Run each model with the SAME settings, plugged in, with the laptop in its performance mode. Add --no-half for FP32."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.detector import load_model, default_device
from pipeline.evalutils import list_images

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--no-half", action="store_true")
ap.add_argument("--name", default=None)
a = ap.parse_args()

import torch, cv2
wp = Path(a.weights)
name = a.name or (wp.parent.parent.name if wp.parent.name == "weights" else wp.stem)
device = default_device()
half = (not a.no_half) and device != "cpu"
model = load_model(a.weights)
paths = list_images(a.images)
frames = [cv2.imread(str(p)) for p in (paths * (a.n // max(len(paths), 1) + 2))[: a.n + a.warmup]]
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
pre, inf, post = [], [], []
t_all = None
for i, fr in enumerate(frames):
    if i == a.warmup:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_all = time.perf_counter()
    r = model.predict(fr, imgsz=a.imgsz, conf=a.conf, half=half, device=device, verbose=False)[0]
    if i >= a.warmup:
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
if torch.cuda.is_available():
    torch.cuda.synchronize()
wall = time.perf_counter() - t_all
res = {"name": name, "imgsz": a.imgsz, "precision": "fp16" if half else "fp32", "n_timed": len(inf),
       "ms_pre": float(np.mean(pre)), "ms_inf": float(np.mean(inf)), "ms_post": float(np.mean(post)),
       "ms_total_model": float(np.mean(pre) + np.mean(inf) + np.mean(post)),
       "fps_model": 1000.0 / float(np.mean(pre) + np.mean(inf) + np.mean(post)),
       "fps_wall_incl_python": len(inf) / wall,
       "p95_ms_inf": float(np.percentile(inf, 95)),
       "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
out = ROOT / "outputs" / "tables"
out.mkdir(parents=True, exist_ok=True)
(out / f"bench_{name}_{a.imgsz}_{res['precision']}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
