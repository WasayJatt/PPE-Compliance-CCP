"""Pure helpers for operating-point evaluation and error analysis (no Ultralytics dependency)."""
from pathlib import Path
import numpy as np
from .mot_metrics import iou_matrix
from .associate import ioa_matrix

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(arg):
    p = Path(arg)
    if p.is_file() and p.suffix == ".txt":
        return [Path(l.strip()) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXT)


def label_path(img):
    s = str(img).replace("\\", "/")
    i = s.rfind("/images/")
    return Path(s[:i] + "/labels/" + s[i + 8:]).with_suffix(".txt") if i >= 0 else Path(s).with_suffix(".txt")


def read_gt(lp, w, h):
    """YOLO txt -> (cls ids (N,), xyxy pixels (N,4)). Polygon rows are converted to bounding boxes."""
    cls, boxes = [], []
    if Path(lp).exists():
        for line in Path(lp).read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c = int(float(v[0]))
            nums = list(map(float, v[1:]))
            if len(nums) == 4:
                cx, cy, bw, bh = nums
                x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            else:
                xs, ys = nums[0::2], nums[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            cls.append(c)
            boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
    return np.array(cls, int), np.array(boxes, float).reshape(-1, 4)


def match_class(pred_boxes, pred_conf, gt_boxes, iou_thr=0.5):
    """Greedy confidence-ordered matching for ONE class in ONE image.
    Returns (tp, fp_indices, fn_indices) with indices into the given arrays."""
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    order = np.argsort(-np.asarray(pred_conf, float).reshape(-1)) if len(pred_boxes) else np.array([], int)
    used = np.zeros(len(gt_boxes), bool)
    iou = iou_matrix(pred_boxes, gt_boxes)
    tp, fp = 0, []
    for i in order:
        if len(gt_boxes):
            cand = np.where(~used, iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= iou_thr:
                used[j] = True; tp += 1; continue
        fp.append(int(i))
    return tp, fp, [int(j) for j in np.where(~used)[0]]


def match_class_ignore(pred_boxes, pred_conf, gt_boxes, gt_ignore, pred_ignore, iou_thr=0.5):
    """match_class with Caltech-style ignore rules for ONE class in ONE image.
    - GT flagged in gt_ignore is not scored: if missed it is not a FN, if hit it is not a TP.
    - a detection that fails to match a scored GT is dropped (neither FP nor TP) when it is itself flagged in
      pred_ignore (too small to be in scope) or overlaps an ignored GT.
    Returns (tp, fp_indices, fn_indices, n_ignored_detections); indices refer to the arrays passed in."""
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    gt_ignore = np.asarray(gt_ignore, bool).reshape(-1)
    pred_ignore = np.asarray(pred_ignore, bool).reshape(-1)
    valid = np.where(~gt_ignore)[0]
    ign = np.where(gt_ignore)[0]
    tp, fp0, fn_local = match_class(pred_boxes, pred_conf, gt_boxes[valid], iou_thr)
    fn = [int(valid[j]) for j in fn_local]
    iou_ign = iou_matrix(pred_boxes, gt_boxes[ign]) if len(ign) and len(pred_boxes) else None
    fp, n_ign = [], 0
    for i in fp0:
        if pred_ignore[i] or (iou_ign is not None and iou_ign[i].max() >= iou_thr):
            n_ign += 1
        else:
            fp.append(i)
    return tp, fp, fn, n_ign


def occlusion_score(box, cls_name, person_boxes):
    pb = np.asarray(person_boxes, float).reshape(-1, 4)
    if len(pb) == 0:
        return 0.0
    if cls_name == "person":
        iou = iou_matrix(np.asarray(box, float)[None], pb)[0]
        iou = iou[iou < 0.9]                       # drop the box itself
        return float(iou.max()) if len(iou) else 0.0
    ioa = np.sort(ioa_matrix(np.asarray(box, float)[None], pb)[0])[::-1]
    return float(ioa[1]) if len(ioa) > 1 else 0.0  # PPE lying inside TWO person boxes = ambiguous / overlapped


def error_attributes(img_bgr, box, cls_name, person_boxes, small_px=32):
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    area = max(0, (x2 - x1) * (y2 - y1))
    crop = img_bgr[y1:y2, x1:x2]
    bright = float(crop.mean()) if crop.size else 0.0
    occl = occlusion_score(box, cls_name, person_boxes)
    if area < small_px * small_px:
        cause = "small_object"
    elif occl >= 0.3:
        cause = "occlusion"
    elif bright < 70 or bright > 200:
        cause = "lighting"
    else:
        cause = "lookalike_or_other"
    return {"area_px": area, "brightness": round(bright, 1), "occlusion": round(occl, 3), "cause_auto": cause}
