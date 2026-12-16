"""Choose per-class confidence thresholds for ONE model from a VALIDATION list (never from the test set).

  python scripts/tune_thresholds.py --weights runs/rtdetr_l/weights/best.pt --split data/processed/lists/val.txt \
         --out configs/thresholds_rtdetr_l.json

Rule per class: take the HIGHEST threshold whose recall still reaches the class target (so precision is as high as
possible while meeting the recall target). If a class cannot reach its target, use the threshold with the best F2.
Use the SAME ignore flags here and in evaluate.py (--min-gt-frac, --max-head-aspect), then test with:
  python scripts/evaluate.py ... --thresholds configs/thresholds_<model>.json   (the pipeline accepts the same file)
"""
import argparse, json, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.detector import load_model, default_device
from pipeline.evalutils import list_images, label_path, read_gt, match_class_ignore

DEFAULT_TARGETS = {"person": 0.95, "helmet": 0.90, "no_helmet": 0.92, "vest": 0.90, "no_vest": 0.90}


def collect(model, paths, imgsz, min_conf, iou_nms, half, device):
    data = []
    stream = model.predict(source=[str(p) for p in paths], stream=True, imgsz=imgsz, conf=min_conf, iou=iou_nms,
                           half=half, device=device, verbose=False)
    for r in stream:
        H, W = r.orig_img.shape[:2]
        gc, gb = read_gt(label_path(r.path), W, H)
        if len(r.boxes):
            pb, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
            pk = r.boxes.cls.cpu().numpy().astype(int)
        else:
            pb, pc, pk = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        data.append((gc, gb, pk, pc, pb, H))
    return data


def sweep(data, cid, grid, iou_match=0.5, min_frac=0.0, cname="", max_aspect=None):
    """Returns arrays (recall, precision, f2) over the threshold grid for class id cid, plus the scored GT count.
    Uses the same ignore rules as scripts/evaluate.py (min_frac, max_aspect) so tuning and testing agree."""
    per_img, n_gt = [], 0
    for gc, gb, pk, pc, pb, H in data:
        gbc = gb[gc == cid]
        if len(gbc):
            g_ign = np.minimum(gbc[:, 2] - gbc[:, 0], gbc[:, 3] - gbc[:, 1]) / H < min_frac
            if max_aspect and cname in ("helmet", "no_helmet"):
                g_ign = g_ign | (((gbc[:, 3] - gbc[:, 1]) / np.maximum(gbc[:, 2] - gbc[:, 0], 1e-6)) > max_aspect)
        else:
            g_ign = np.zeros(0, bool)
        P = pk == cid
        pbc, pcc = pb[P], pc[P]
        p_ign = (np.minimum(pbc[:, 2] - pbc[:, 0], pbc[:, 3] - pbc[:, 1]) / H < min_frac) if len(pbc) else np.zeros(0, bool)
        n_gt += int((~g_ign).sum())
        per_img.append((gbc, g_ign, pbc, pcc, p_ign))
    rec, prec, f2 = [], [], []
    for t in grid:
        tp = fp = 0
        for gbc, g_ign, pbc, pcc, p_ign in per_img:
            m = pcc >= t
            a, b, _, _ = match_class_ignore(pbc[m], pcc[m], gbc, g_ign, p_ign[m], iou_match)
            tp += a; fp += len(b)
        r = tp / n_gt if n_gt else float("nan")
        p = tp / (tp + fp) if (tp + fp) else 0.0
        rec.append(r); prec.append(p)
        f2.append(5 * p * r / (4 * p + r) if (p + r) > 0 else 0.0)
    return np.array(rec), np.array(prec), np.array(f2), n_gt


def choose(rec, prec, f2, grid, target):
    ok = np.where(rec >= target)[0]
    if len(ok):
        return float(grid[ok[-1]]), True
    return float(grid[int(np.argmax(f2))]), False


def main():
    logging.getLogger("ultralytics").addFilter(lambda rec: "'half' is deprecated" not in rec.getMessage())
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--iou-nms", type=float, default=0.6)
    ap.add_argument("--targets", nargs="*", default=[], help="e.g. person=0.95 no_helmet=0.92")
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--min-gt-frac", type=float, default=0.0, help="same ignore rule as evaluate.py")
    ap.add_argument("--max-head-aspect", type=float, default=None, help="same ignore rule as evaluate.py")
    ap.add_argument("--no-half", action="store_true")
    a = ap.parse_args()
    targets = dict(DEFAULT_TARGETS)
    for kv in a.targets:
        k, v = kv.split("="); targets[k] = float(v)
    paths = list_images(a.split)
    if not paths:
        sys.exit(f"no images in {a.split}")
    model = load_model(a.weights)
    names = {int(k): v for k, v in model.names.items()}
    device = default_device()
    half = (not a.no_half) and device != "cpu"
    data = collect(model, paths, a.imgsz, a.min_conf, a.iou_nms, half, device)
    grid = np.round(np.arange(a.min_conf, 0.96, 0.01), 2)
    out = {"weights": a.weights, "split": str(a.split), "imgsz": a.imgsz, "min_gt_frac": a.min_gt_frac,
           "max_head_aspect": a.max_head_aspect, "targets": targets, "thresholds": {}, "table": {}}
    print(f"{len(paths)} images from {a.split}  (imgsz {a.imgsz})")
    print(f"{'class':<11}{'GT':>6}{'target':>8}{'thr':>7}{'recall':>9}{'prec':>8}   met   P/R at thr 0.1 | 0.3 | 0.5")
    for cid, cname in names.items():
        rec, prec, f2, n_gt = sweep(data, cid, grid, a.iou_match, a.min_gt_frac, cname, a.max_head_aspect)
        if n_gt == 0:
            print(f"{cname:<11}{0:>6}  (no GT in this split - keeping default 0.25)"); out["thresholds"][cname] = 0.25; continue
        t, met = choose(rec, prec, f2, grid, targets.get(cname, 0.9))
        i = int(np.argmin(np.abs(grid - t)))
        ref = " | ".join(f"{prec[int(np.argmin(np.abs(grid - x)))]:.2f}/{rec[int(np.argmin(np.abs(grid - x)))]:.2f}" for x in (0.1, 0.3, 0.5))
        print(f"{cname:<11}{n_gt:>6}{targets.get(cname, 0.9):>8.2f}{t:>7.2f}{rec[i]:>9.3f}{prec[i]:>8.3f}   {'yes' if met else 'NO '}   {ref}")
        out["thresholds"][cname] = t
        out["table"][cname] = {"gt": n_gt, "recall": float(rec[i]), "precision": float(prec[i]), "target_met": bool(met)}
        if n_gt < 50:
            print(f"   [warn] only {n_gt} GT boxes for {cname}: this threshold is noisy")
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", a.out, "(thresholds only:", json.dumps(out["thresholds"]) + ")")


if __name__ == "__main__":
    main()
