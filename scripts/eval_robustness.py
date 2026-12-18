"""Robustness stress test on test_public (60 images). Degraded copies go to outputs/robustness/<cond>/ only
(data/ is never modified). Conditions (seed 42): clean, low_light (gamma 2.4, brightness x0.45), motion_blur
(11x11 horizontal kernel), noise_haze (Gaussian sigma 25 + contrast 0.6 toward grey), low_light_clahe (mitigation:
LAB CLAHE applied to the low-light images). Output: outputs/benchmarks/robustness_results.json"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.evalutils import list_images, label_path
from pipeline.privacy import clahe_enhance
OUT = ROOT / "outputs" / "robustness"; BEN = ROOT / "outputs" / "benchmarks"; BEN.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

def low_light(im):
    x = (im.astype(np.float32) / 255.0) ** 2.4 * 0.45
    return np.clip(x * 255, 0, 255).astype(np.uint8)

def motion_blur(im):
    k = np.zeros((11, 11), np.float32); k[5, :] = 1.0 / 11
    return cv2.filter2D(im, -1, k)

def noise_haze(im):
    x = im.astype(np.float32) * 0.6 + 0.4 * 160 + rng.normal(0, 25, im.shape)
    return np.clip(x, 0, 255).astype(np.uint8)

COND = {"clean": lambda im: im, "low_light": low_light, "motion_blur": motion_blur, "noise_haze": noise_haze,
        "low_light_clahe": lambda im: clahe_enhance(low_light(im))}

def build():
    paths = list_images(ROOT / "data/processed/lists/test_public.txt")
    lists = {}
    for c, f in COND.items():
        d = OUT / c; (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
        for p in paths:
            im = cv2.imread(str(p)); cv2.imwrite(str(d / "images" / p.name), f(im), [cv2.IMWRITE_JPEG_QUALITY, 95])
            lp = label_path(p)
            if lp.exists(): shutil.copy(lp, d / "labels" / lp.name)
        lists[c] = d / "list.txt"
        lists[c].write_text("\n".join((d / "images" / p.name).as_posix() for p in paths), encoding="utf-8")
    return lists, paths

def ev(model, w, thr, c, lst):
    name = f"rob_{model}_{c}"
    env = dict(os.environ, YOLO_AUTOINSTALL="false")
    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--weights", w, "--split", str(lst), "--imgsz", "640",
                        "--thresholds", thr, "--name", name, "--split-name", c, "--workers", "0"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    j = ROOT / "outputs/tables" / f"eval_{name}_{c}.json"
    if not j.exists(): return {"error": (r.stdout + r.stderr)[-800:]}
    d = json.loads(j.read_text()); pc = d["per_class"]
    tp = sum(v["tp"] for v in pc.values()); gt = sum(v["gt"] for v in pc.values())
    return {"map50": d["map50"], "map50_95": d["map5095"], "recall": {k: v["recall"] for k, v in pc.items()},
            "overall_recall": tp / gt if gt else None}

def main():
    lists, paths = build()
    frames = [cv2.imread(str(p)) for p in paths[:30]]
    cap = cv2.VideoCapture(str(ROOT / "data/local/raw_clips/D1.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, 125)
    ok, hd = cap.read(); cap.release()
    def ms(f, ims, n=3):
        t = time.perf_counter()
        for _ in range(n):
            for im in ims: f(im)
        return 1000 * (time.perf_counter() - t) / (n * len(ims))
    lat = {"clahe_ms_per_test_image": ms(clahe_enhance, frames), "clahe_ms_per_1080p_frame": ms(clahe_enhance, [hd] * 10)}
    models = {"rtdetr_l": ("runs/rtdetr_l/weights/best.pt", "configs/thresholds_rtdetr_l.json"),
              "yolo11m_640": ("runs/yolo11m/weights/best.pt", "configs/thresholds_yolo11m.json")}
    jobs = {(m, c): None for m in models for c in COND}
    with ThreadPoolExecutor(3) as ex:
        futs = {k: ex.submit(ev, k[0], models[k[0]][0], models[k[0]][1], k[1], lists[k[1]]) for k in jobs}
        res = {m: {c: futs[(m, c)].result() for c in COND} for m in models}
    summ = {}
    for m, r in res.items():
        deg = {c: r[c].get("map50") for c in ("low_light", "motion_blur", "noise_haze") if r[c].get("map50") is not None}
        weakest = min(deg, key=deg.get) if deg else None
        ll, cl = r["low_light"], r["low_light_clahe"]
        summ[m] = {"weakest_condition_by_map50": weakest,
                   "clahe_map50_change": (cl["map50"] - ll["map50"]) if cl.get("map50") is not None and ll.get("map50") is not None else None,
                   "clahe_no_helmet_recall_change": (cl["recall"]["no_helmet"] - ll["recall"]["no_helmet"]) if "recall" in cl and "recall" in ll else None}
    out = {"split": "test_public (60 images)", "seed": 42, "imgsz": 640,
           "conditions": {"low_light": "gamma 2.4 then brightness x0.45", "motion_blur": "11x11 horizontal kernel",
                          "noise_haze": "contrast x0.6 toward grey 160 + Gaussian noise sigma 25",
                          "low_light_clahe": "low_light + LAB CLAHE (clip 2.0, 8x8 tiles)"},
           "results": res, "summary": summ, "latency": lat}
    (BEN / "robustness_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summ, "latency": lat}, indent=2))

if __name__ == "__main__":
    main()
