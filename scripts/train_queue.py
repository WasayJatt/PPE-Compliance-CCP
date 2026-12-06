"""Train several detectors back to back with an IDENTICAL setup (fair comparison), resumable.

  python scripts/train_queue.py --models yolo11m rtdetr-l --epochs 60 --imgsz 640
  python scripts/train_queue.py --models yolo11s --epochs 30 --data data/processed/ppe_plain.yaml --tag _nobalance

Same data, imgsz, epochs, seed, COCO-pretrained start; each family keeps its recommended optimizer ('auto').
Finished runs are skipped (DONE marker); interrupted runs resume from last.pt. OOM -> batch halved and retried.
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(name):
    from ultralytics import YOLO, RTDETR
    w = name if name.endswith(".pt") else f"{name}.pt"
    return RTDETR(w) if name.lower().startswith("rtdetr") else YOLO(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11m", "rtdetr-l"])
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "ppe.yaml"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "none"])
    ap.add_argument("--tag", default="", help="suffix for run names, e.g. _nobalance or _960")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    import torch, ultralytics
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"GPU: {gpu} | torch {torch.__version__} | ultralytics {ultralytics.__version__}")

    for m in a.models:
        run = m.lower().replace("-", "_").replace(".pt", "") + a.tag
        rdir = runs / run
        if (rdir / "DONE").exists() and not a.force:
            print(f"[skip] {run} already finished"); continue
        batch, attempt = a.batch, 0
        while True:
            t0 = time.time()
            try:
                last = rdir / "weights" / "last.pt"
                resume = last.exists() and not a.force
                model = build(str(last) if resume else m)
                kw = dict(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=batch, seed=a.seed, deterministic=True,
                          workers=a.workers, cache=False if a.cache == "none" else a.cache, amp=True,
                          patience=a.patience, project=str(runs), name=run, exist_ok=True, plots=True)
                print(f"\n=== training {run} (batch={batch}, resume={resume}) ===")
                res = model.train(resume=True) if resume else model.train(**kw)
                meta = {"run": run, "model": m, "gpu": gpu, "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "args": vars(a), "batch_used": batch,
                        "train_minutes": round((time.time() - t0) / 60, 1)}
                try:
                    meta["final_metrics"] = {k: float(v) for k, v in res.results_dict.items()}
                except Exception:
                    pass
                (rdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                (rdir / "DONE").write_text("ok")
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower() and attempt < 2 and batch > 2:
                    attempt += 1; batch //= 2
                    print(f"[OOM] retrying {run} with batch={batch}")
                    torch.cuda.empty_cache(); continue
                raise
    print("\nall queued runs finished")


if __name__ == "__main__":
    main()
