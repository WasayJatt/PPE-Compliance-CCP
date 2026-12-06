"""Print / save the environment (hardware, driver, library versions). Required by the brief: seeds + hardware stated."""
import json, platform, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu": platform.processor()}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 1), cuda=torch.version.cuda)
except Exception as e:
    info["torch_error"] = str(e)
for mod in ("ultralytics", "cv2", "numpy", "scipy", "onnxruntime"):
    try:
        m = __import__(mod)
        info[mod] = getattr(m, "__version__", "?")
    except Exception:
        info[mod] = None
try:
    info["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,power.limit,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10).stdout.strip()
except Exception:
    info["nvidia_smi"] = None
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / "runs" / "hardware.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps(info, indent=2))
if not info.get("cuda_available"):
    print("\n[warn] CUDA not available: training would fall back to CPU. Reinstall torch with a CUDA build.")
