"""Mitigation for the WEAKEST condition (noise_haze): non-local-means denoise + LAB CLAHE (dehaze contrast).
Re-uses the degraded noise_haze images from eval_robustness.py and appends results to robustness_results.json."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from eval_robustness import ev, OUT, BEN
from pipeline.privacy import clahe_enhance

def fix(im):
    return clahe_enhance(cv2.fastNlMeansDenoisingColored(im, None, 10, 10, 7, 21), clip=3.0)

def main():
    src = OUT / "noise_haze"; d = OUT / "noise_haze_denoise_clahe"
    (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
    imgs = sorted((src / "images").glob("*.jpg")); t = time.perf_counter()
    for p in imgs:
        cv2.imwrite(str(d / "images" / p.name), fix(cv2.imread(str(p))), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lp = src / "labels" / (p.stem + ".txt")
        if lp.exists(): (d / "labels" / lp.name).write_bytes(lp.read_bytes())
    ms_img = 1000 * (time.perf_counter() - t) / len(imgs)
    cap = cv2.VideoCapture(str(ROOT / "data/local/raw_clips/D1.mp4")); cap.set(1, 125); ok, hd = cap.read(); cap.release()
    t = time.perf_counter(); [fix(hd) for _ in range(3)]; ms_hd = 1000 * (time.perf_counter() - t) / 3
    lst = d / "list.txt"; lst.write_text("\n".join((d / "images" / p.name).as_posix() for p in imgs), encoding="utf-8")
    models = {"rtdetr_l": ("runs/rtdetr_l/weights/best.pt", "configs/thresholds_rtdetr_l.json"),
              "yolo11m_640": ("runs/yolo11m/weights/best.pt", "configs/thresholds_yolo11m.json")}
    with ThreadPoolExecutor(2) as ex:
        res = {m: ex.submit(ev, m, w, th, "noise_haze_denoise_clahe", lst) for m, (w, th) in models.items()}
        res = {m: f.result() for m, f in res.items()}
    j = json.loads((BEN / "robustness_results.json").read_text())
    j["conditions"]["noise_haze_denoise_clahe"] = "mitigation for weakest condition: fastNlMeans denoise (h=10) + LAB CLAHE clip 3.0"
    for m, r in res.items():
        j["results"][m]["noise_haze_denoise_clahe"] = r
        nh = j["results"][m]["noise_haze"]
        j["summary"][m]["weakest_mitigation_map50_change"] = r["map50"] - nh["map50"]
        j["summary"][m]["weakest_mitigation_person_recall_change"] = r["recall"]["person"] - nh["recall"]["person"]
        j["summary"][m]["weakest_mitigation_no_helmet_recall_change"] = r["recall"]["no_helmet"] - nh["recall"]["no_helmet"]
    j["latency"]["denoise_clahe_ms_per_test_image"] = ms_img; j["latency"]["denoise_clahe_ms_per_1080p_frame"] = ms_hd
    (BEN / "robustness_results.json").write_text(json.dumps(j, indent=2), encoding="utf-8")
    print(json.dumps({m: {"map50": r["map50"], "recall": r["recall"]} for m, r in res.items()}, indent=1), ms_img, ms_hd)

if __name__ == "__main__":
    main()
