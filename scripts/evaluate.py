"""Evaluate a detector on a split: official mAP + operating-point per-class recall/precision + error dump.

  python scripts/evaluate.py --weights runs/yolo11m/weights/best.pt --split data/processed/lists/test_local.txt
  python scripts/evaluate.py --weights ... --split data/processed/lists/test_public.txt --dump-errors

Recall/precision are reported AT THE PIPELINE'S OPERATING THRESHOLDS (configs/thresholds.json, or --conf for one
uniform value): recall at an arbitrary low threshold can be inflated, so always read recall next to precision.
"""
import argparse, csv, json, sys, tempfile
from pathlib import Path
import numpy as np
import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.detector import load_model, load_thresholds, default_device
from pipeline.evalutils import list_images, label_path, read_gt, match_class_ignore, error_attributes

MIN = {"person": 0.90, "no_helmet": 0.85}     # brief's minimum acceptance
TARGET = {"person": 0.95, "no_helmet": 0.92}  # our margin targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True, help="list .txt of image paths, or an images/ folder")
    ap.add_argument("--name", default=None)
    ap.add_argument("--split-name", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=None, help="uniform operating threshold (default: thresholds.json)")
    ap.add_argument("--thresholds", default=str(ROOT / "configs" / "thresholds.json"))
    ap.add_argument("--iou-nms", type=float, default=0.6)
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--min-gt-frac", type=float, default=0.0,
                    help="ignore (do not score) objects whose SHORTER side is below this fraction of the image height "
                         "(e.g. 0.015 = about 16 px at 1080p). Applies to operating-point metrics only, not to mAP.")
    ap.add_argument("--max-head-aspect", type=float, default=None,
                    help="ignore helmet/no_helmet GT boxes taller than this height/width ratio (labels drawn on bodies)")
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dump-errors", action="store_true")
    ap.add_argument("--max-error-crops", type=int, default=400)
    a = ap.parse_args()

    wp = Path(a.weights)
    name = a.name or (wp.parent.parent.name if wp.parent.name == "weights" else wp.stem)
    split_name = a.split_name or Path(a.split).stem
    if a.min_gt_frac > 0:
        split_name += f"_f{a.min_gt_frac:g}"
    if a.max_head_aspect:
        split_name += f"_a{a.max_head_aspect:g}"
    out_t, out_e = ROOT / "outputs" / "tables", ROOT / "outputs" / "errors" / name / split_name
    out_t.mkdir(parents=True, exist_ok=True)
    paths = list_images(a.split)
    if not paths:
        sys.exit(f"no images found in {a.split}")
    model = load_model(a.weights)
    names = {int(k): v for k, v in model.names.items()}
    device = default_device()
    half = (not a.no_half) and device != "cpu"
    thr = load_thresholds(a.thresholds)
    if a.conf is not None:
        thr = {k: a.conf for k in thr}
    min_conf = min(thr.values())

    # 1) official mAP (Ultralytics validator, low conf, per-class AP)
    res = {"map50": None, "map5095": None, "ap50": {}, "ap5095": {}}
    lst = Path(tempfile.mkdtemp()) / "eval.txt"
    lst.write_text("\n".join(p.resolve().as_posix() for p in paths), encoding="utf-8")
    ypath = lst.with_suffix(".yaml")
    ypath.write_text(yaml.safe_dump({"path": str(ROOT), "train": lst.as_posix(), "val": lst.as_posix(),
                                     "names": names}), encoding="utf-8")
    try:
        m = model.val(data=str(ypath), split="val", imgsz=a.imgsz, conf=0.001, iou=a.iou_nms, plots=False,
                      verbose=False, half=half, device=device, batch=1, workers=a.workers)
        res["map50"], res["map5095"] = float(m.box.map50), float(m.box.map)
        for i, ci in enumerate(m.box.ap_class_index):
            res["ap50"][names[int(ci)]] = float(m.box.ap50[i])
            res["ap5095"][names[int(ci)]] = float(m.box.maps[int(ci)])
    except Exception as e:
        print("[warn] Ultralytics val failed, continuing with operating-point metrics only:", e)

    # 2) operating-point matching
    stats = {n: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "ignored_gt": 0, "ignored_det": 0} for n in names.values()}
    errors = []
    stream = model.predict(source=[str(p) for p in paths], stream=True, imgsz=a.imgsz, conf=min_conf, iou=a.iou_nms,
                           half=half, device=device, verbose=False)
    for r in stream:
        img = r.orig_img
        H, W = img.shape[:2]
        gc, gb = read_gt(label_path(r.path), W, H)
        pb = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        pc = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        pk = r.boxes.cls.cpu().numpy().astype(int) if len(r.boxes) else np.zeros(0, int)
        keep = np.array([c >= thr.get(names[k], min_conf) for k, c in zip(pk, pc)], bool) if len(pk) else np.zeros(0, bool)
        pb, pc, pk = pb[keep], pc[keep], pk[keep]
        person_ids = [i for i, n in names.items() if n == "person"]
        persons = gb[np.isin(gc, person_ids)] if person_ids else np.zeros((0, 4))
        g_short = np.minimum(gb[:, 2] - gb[:, 0], gb[:, 3] - gb[:, 1]) / H if len(gb) else np.zeros(0)
        p_short = np.minimum(pb[:, 2] - pb[:, 0], pb[:, 3] - pb[:, 1]) / H if len(pb) else np.zeros(0)
        g_ign_all = g_short < a.min_gt_frac
        p_ign_all = p_short < a.min_gt_frac
        for cid, cname in names.items():
            P, G = pk == cid, gc == cid
            g_ign = g_ign_all[G].copy()
            if a.max_head_aspect and cname in ("helmet", "no_helmet") and G.any():
                gbb = gb[G]
                g_ign |= ((gbb[:, 3] - gbb[:, 1]) / np.maximum(gbb[:, 2] - gbb[:, 0], 1e-6)) > a.max_head_aspect
            tp, fp_i, fn_i, n_ign = match_class_ignore(pb[P], pc[P], gb[G], g_ign, p_ign_all[P], a.iou_match)
            s = stats[cname]
            s["gt"] += int((~g_ign).sum()); s["ignored_gt"] += int(g_ign.sum()); s["ignored_det"] += n_ign
            s["tp"] += tp; s["fp"] += len(fp_i); s["fn"] += len(fn_i)
            if a.dump_errors:
                for kind, idxs, boxes, confs in (("FN", fn_i, gb[G], None), ("FP", fp_i, pb[P], pc[P])):
                    for i in idxs:
                        at = error_attributes(img, boxes[i], cname, persons)
                        errors.append({"kind": kind, "class": cname, "image": str(r.path),
                                       "box": [round(float(v), 1) for v in boxes[i]],
                                       "conf": round(float(confs[i]), 3) if confs is not None else "", **at})

    per = {}
    for n, s in stats.items():
        rec = s["tp"] / s["gt"] if s["gt"] else float("nan")
        prec = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else float("nan")
        per[n] = {**s, "recall": rec, "precision": prec, "ap50": res["ap50"].get(n), "ap5095": res["ap5095"].get(n)}
    result = {"name": name, "split": split_name, "weights": str(wp), "n_images": len(paths), "imgsz": a.imgsz,
              "thresholds": thr, "min_gt_frac": a.min_gt_frac, "max_head_aspect": a.max_head_aspect,
              "iou_match": a.iou_match, "map50": res["map50"], "map5095": res["map5095"], "per_class": per}
    (out_t / f"eval_{name}_{split_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{name} on {split_name} ({len(paths)} images)   mAP50={res['map50']}  mAP50-95={res['map5095']}")
    print(f"{'class':<11}{'GT':>6}{'TP':>6}{'FP':>6}{'FN':>6}{'recall':>9}{'prec':>8}{'AP50':>8}{'AP50-95':>9}")
    for n, p in per.items():
        f = lambda v: "   -  " if v is None or (isinstance(v, float) and v != v) else f"{v:6.3f}"
        print(f"{n:<11}{p['gt']:>6}{p['tp']:>6}{p['fp']:>6}{p['fn']:>6}{f(p['recall']):>9}{f(p['precision']):>8}"
              f"{f(p['ap50']):>8}{f(p['ap5095']):>9}")
    if a.min_gt_frac > 0 or a.max_head_aspect:
        print(f"ignore rules: min_gt_frac={a.min_gt_frac} max_head_aspect={a.max_head_aspect} -> ignored GT "
              + str({n: p["ignored_gt"] for n, p in per.items()}) + "  (mAP above is NOT filtered)")
    for c in MIN:
        if c in per and per[c]["gt"]:
            r_ = per[c]["recall"]
            tag = "PASS (target met)" if r_ >= TARGET[c] else "PASS (min only)" if r_ >= MIN[c] else "FAIL"
            print(f"acceptance {c} recall {r_:.3f}: min {MIN[c]} / target {TARGET[c]} -> {tag}")

    if a.dump_errors and errors:
        with open(out_t / f"errors_{name}_{split_name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(errors[0].keys())); w.writeheader(); w.writerows(errors)
        by = {}
        for e in errors:
            by.setdefault(e["cause_auto"], []).append(e)
        print("\nerrors by auto-cause:", {k: len(v) for k, v in by.items()}, "(review crops, fix labels of causes)")
        n = 0
        for cause, lst_ in by.items():
            d = out_e / cause
            d.mkdir(parents=True, exist_ok=True)
            for k, e in enumerate(sorted(lst_, key=lambda e: -e["area_px"])[: max(1, a.max_error_crops // len(by))]):
                im = cv2.imread(e["image"])
                if im is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in e["box"]]
                pad = 60
                crop = im[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad].copy()
                ox, oy = min(pad, max(0, x1)), min(pad, max(0, y1))
                cv2.rectangle(crop, (ox, oy), (ox + (x2 - x1), oy + (y2 - y1)),
                              (0, 0, 255) if e["kind"] == "FN" else (255, 0, 0), 2)
                cv2.imwrite(str(d / f"{e['kind']}_{e['class']}_{k:03d}.jpg"), crop); n += 1
        print(f"saved {n} error crops under {out_e}")


if __name__ == "__main__":
    main()
