"""3-model consensus analysis for the own (local) frames. NON-DESTRUCTIVE.

  python scripts/consensus_labels.py

Models: runs/yolo11m (640), runs/yolo11m_960 (960), runs/rtdetr_l (640), each with its tuned per-class thresholds.
Writes ONLY to outputs/consensus/ :
  labels/<clip>/<frame>.txt      consensus YOLO labels (>= 2 of 3 models agree on class + box, IoU >= 0.5)
  labels_per_model/...           raw predictions of each model (for reference)
  frames.csv                     one row per frame: agreement status, box counts, reasons
  boxes.csv                      one row per consensus / disputed box with per-model support
  verdicts.csv                   TEMPLATE for Wasay: fill 'verdict' = ok | fix | skip per frame
  sheets/<group>_pNN.png         contact sheets (boxes coloured by agreement)
  previews/                      small copies of representative sheets
  D1_frame0.png, D1_frame0_grid.png, D1_frame0_grid_zone.png
Existing data/local/<clip>/labels are only READ (drawn in grey on the sheets for comparison).
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.detector import Detector, load_thresholds  # noqa: E402

CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
SHORT = ["per", "helm", "NOHELM", "vest", "NOVEST"]
CLIPS = {
    "train": [f"A{i}" for i in range(1, 12)],
    "val": [f"B{i}" for i in range(1, 6)],
    "test": [f"C{i}" for i in range(1, 5)],
}
MODELS = [
    ("yolo11m", ROOT / "runs/yolo11m/weights/best.pt", 640, ROOT / "configs/thresholds_yolo11m.json"),
    ("yolo11m_960", ROOT / "runs/yolo11m_960/weights/best.pt", 960, ROOT / "configs/thresholds_yolo11m_960.json"),
    ("rtdetr_l", ROOT / "runs/rtdetr_l/weights/best.pt", 640, ROOT / "configs/thresholds_rtdetr_l.json"),
]
OUT = ROOT / "outputs" / "consensus"
IOU_T = 0.5
# BGR colours
COL = {"A3": (0, 200, 0), "A2": (0, 220, 255), "D": (0, 0, 255), "PRE": (170, 170, 170), "CONFLICT": (255, 0, 255)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def read_yolo(path, W, H):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0])); x, y, w, h = map(float, v[1:5])
        out.append((c, [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
    return out


def to_yolo(c, b, W, H):
    x1, y1, x2, y2 = b
    return f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def cluster(preds):
    """preds: list of (model_idx, cls, conf, box). Greedy: highest conf first, same class, IoU>=0.5, one box per model."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][2])
    clusters = []
    for i in order:
        m, c, conf, box = preds[i]
        best, best_iou = None, IOU_T
        for cl in clusters:
            if cl["cls"] != c or m in cl["models"]:
                continue
            v = iou(box, cl["rep"])
            if v >= best_iou:
                best, best_iou = cl, v
        if best is None:
            clusters.append({"cls": c, "models": {m}, "members": [i], "rep": list(box)})
        else:
            best["models"].add(m); best["members"].append(i)
            ws = [preds[j][2] for j in best["members"]]
            best["rep"] = list(np.average([preds[j][3] for j in best["members"]], axis=0, weights=ws))
    return clusters


def analyse_frame(preds, pre):
    clusters = cluster(preds)
    for k, cl in enumerate(clusters):
        cl["id"] = k
        cl["conflict_with"] = []
    # class conflicts: overlapping clusters of different classes in the same 'slot' (helmet vs no_helmet, vest vs no_vest, ...)
    for a in range(len(clusters)):
        for b in range(a + 1, len(clusters)):
            ca, cb = clusters[a], clusters[b]
            if ca["cls"] == cb["cls"]:
                continue
            if 0 in (ca["cls"], cb["cls"]):
                continue  # person vs PPE overlap is expected
            if iou(ca["rep"], cb["rep"]) >= IOU_T:
                ca["conflict_with"].append(b); cb["conflict_with"].append(a)
    for cl in clusters:
        n = len(cl["models"])
        if cl["conflict_with"]:
            cl["status"] = "CONFLICT"
        elif n == 3:
            cl["status"] = "A3"
        elif n == 2:
            cl["status"] = "A2"
        else:
            cl["status"] = "D"
        cl["missing"] = [MODELS[m][0] for m in range(3) if m not in cl["models"]]
    # compare with existing pre-labels
    used = set()
    pre_unmatched = 0
    pre_cls_mismatch = 0
    for c, b in pre:
        best, bi = None, IOU_T
        for cl in clusters:
            if cl["id"] in used or cl["cls"] != c:
                continue
            v = iou(b, cl["rep"])
            if v >= bi:
                best, bi = cl, v
        if best is None:
            pre_unmatched += 1
            for cl in clusters:
                if cl["cls"] != c and 0 not in (cl["cls"], c) and iou(b, cl["rep"]) >= IOU_T:
                    pre_cls_mismatch += 1
                    break
        else:
            used.add(best["id"])
    cons_not_in_pre = sum(1 for cl in clusters if cl["status"] in ("A3", "A2") and cl["id"] not in used)
    return clusters, {"pre_unmatched": pre_unmatched, "pre_cls_mismatch": pre_cls_mismatch,
                      "consensus_not_in_prelabel": cons_not_in_pre}


def put_label(img, text, x, y, color, scale=0.45, thick=1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(y, th + 2)
    cv2.rectangle(img, (x, y - th - 3), (x + tw + 2, y + 1), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_tile(img_path, clusters, pre, header, tw, th, show_pre=True):
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    head_h = 26
    s = min(tw / W, (th - head_h) / H)
    rw, rh = int(round(W * s)), int(round(H * s))
    small = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    thick = 2 if s > 0.3 else 1
    if show_pre:
        for c, b in pre:
            p1 = (int(b[0] * s) - 2, int(b[1] * s) - 2); p2 = (int(b[2] * s) + 2, int(b[3] * s) + 2)
            cv2.rectangle(small, p1, p2, COL["PRE"], 1)
    for cl in clusters:
        b = cl["rep"]
        col = COL[cl["status"]]
        p1 = (int(b[0] * s), int(b[1] * s)); p2 = (int(b[2] * s), int(b[3] * s))
        cv2.rectangle(small, p1, p2, col, thick if cl["status"] != "D" else 1)
        tag = {"A3": "3", "A2": "2", "D": "1", "CONFLICT": "X"}[cl["status"]]
        if cl["status"] in ("D", "CONFLICT", "A2"):
            put_label(small, f"{SHORT[cl['cls']]}:{tag}", p1[0], p1[1] - 1, col, 0.4)
    tile = np.full((th, tw, 3), 30, np.uint8)
    ox, oy = (tw - rw) // 2, head_h + (th - head_h - rh) // 2
    tile[oy:oy + rh, ox:ox + rw] = small
    cv2.putText(tile, header, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def legend(width):
    bar = np.full((30, width, 3), 15, np.uint8)
    x = 6
    items = [("3/3 models agree", COL["A3"]), ("2/3 agree", COL["A2"]), ("1/3 only (disputed)", COL["D"]),
             ("class conflict (helmet/no_helmet or vest/no_vest)", COL["CONFLICT"]), ("grey = existing RT-DETR pre-label", COL["PRE"])]
    for t, c in items:
        cv2.rectangle(bar, (x, 8), (x + 18, 22), c, -1)
        cv2.putText(bar, t, (x + 24, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        x += 24 + cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 24
    return bar


def make_sheets(items, group, cols, rows, tw, th):
    out_dir = OUT / "sheets"; out_dir.mkdir(parents=True, exist_ok=True)
    per = cols * rows
    paths = []
    for p in range(0, len(items), per):
        chunk = items[p:p + per]
        canvas = np.full((rows * th, cols * tw, 3), 30, np.uint8)
        for i, (img_path, clusters, pre, header) in enumerate(chunk):
            t = render_tile(img_path, clusters, pre, header, tw, th)
            r, c = divmod(i, cols)
            canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        full = np.vstack([legend(canvas.shape[1]), canvas])
        path = out_dir / f"{group}_p{p // per + 1:02d}.png"
        cv2.imwrite(str(path), full)
        paths.append(path)
    return paths


def d1_reference():
    vid = ROOT / "data/local/raw_clips/D1.mp4"
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    info = {"path": str(vid), "width": W, "height": H, "fps": fps, "frames": n, "duration_s": n / fps if fps else None}
    ok, f0 = cap.read()
    # also grab a frame at 5 s and mid for context
    frames = {0: f0}
    for t in (5, 15):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok2, fr = cap.read()
        if ok2:
            frames[t] = fr
    cap.release()
    info["frame0_mean_brightness"] = float(f0.mean()) if ok else None
    cv2.imwrite(str(OUT / "D1_frame0.png"), f0)
    ref_idx, ref = 0, f0
    cap2 = cv2.VideoCapture(str(vid))
    for k in range(min(n, 300)):
        okk, fr = cap2.read()
        if not okk:
            break
        if float(fr.mean()) >= 15.0:
            ref_idx, ref = k, fr
            break
    cap2.release()
    info["reference_frame_index"] = ref_idx
    info["reference_frame_time_s"] = ref_idx / fps if fps else None
    frames["ref"] = ref
    zone = json.loads((ROOT / "configs/zone.json").read_text())
    for t, fr in frames.items():
        g = fr.copy()
        step = 100
        for x in range(0, W, step):
            major = x % 200 == 0
            cv2.line(g, (x, 0), (x, H), (255, 255, 0) if major else (200, 200, 0), 1 if major else 1, cv2.LINE_AA)
            if major:
                put_label(g, str(x), x + 2, 16, (255, 255, 0), 0.5)
                put_label(g, str(x), x + 2, H - 4, (255, 255, 0), 0.5)
        for y in range(0, H, step):
            major = y % 200 == 0
            cv2.line(g, (0, y), (W, y), (255, 255, 0) if major else (200, 200, 0), 1, cv2.LINE_AA)
            if major:
                put_label(g, str(y), 2, y + 16, (255, 255, 0), 0.5)
                put_label(g, str(y), W - 50, y + 16, (255, 255, 0), 0.5)
        name = "D1_frame0_grid" if t == 0 else ("D1_ref_grid" if t == "ref" else f"D1_t{t}s_grid")
        cv2.imwrite(str(OUT / f"{name}.png"), g)
        gz = g.copy()
        poly = np.array(zone["polygon"], np.int32)
        cv2.polylines(gz, [poly], True, (255, 0, 255), 3)
        for i, (px, py) in enumerate(zone["polygon"]):
            cv2.circle(gz, (int(px), int(py)), 6, (255, 0, 255), -1)
            put_label(gz, f"z{i}({px},{py})", int(px) + 6, int(py) - 6, (255, 0, 255), 0.55)
        put_label(gz, "magenta = current configs/zone.json polygon", 10, H - 30, (255, 0, 255), 0.7, 2)
        cv2.imwrite(str(OUT / f"{name}_zone.png"), gz)
    return info, zone


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, clips in CLIPS.items():
        for clip in clips:
            for p in sorted((ROOT / "data/local" / clip / "images").glob("*.jpg")):
                frames.append((split, clip, p))
    print(f"{len(frames)} own frames found")

    preds_all = {str(p): [] for _, _, p in frames}
    dup_removed = Counter()
    model_info = {}
    for mi, (name, w, imgsz, thr_path) in enumerate(MODELS):
        thr = load_thresholds(thr_path)
        det = Detector(w, imgsz=imgsz, thresholds=thr)
        model_info[name] = {"weights": str(w), "imgsz": imgsz, "thresholds": thr, "names": det.names}
        print(f"[{name}] imgsz={imgsz} thr={thr} names={det.names}")
        name2id = {v: k for k, v in det.names.items()}
        for _, clip, p in frames:
            img = cv2.imread(str(p))
            d = det(img)
            lst = []
            for box, conf, nm in zip(d.xyxy, d.conf, d.names):
                if nm in CLASSES:
                    lst.append((mi, CLASSES.index(nm), float(conf), [float(v) for v in box]))
            # drop duplicate boxes of the same class from the same model (RT-DETR often repeats boxes)
            kept = []
            for dd in sorted(lst, key=lambda dd: -dd[2]):
                if all(not (dd[1] == k[1] and iou(dd[3], k[3]) >= 0.7) for k in kept):
                    kept.append(dd)
            dup_removed[name] += len(lst) - len(kept)
            lst = kept
            preds_all[str(p)] += lst
            ld = OUT / "labels_per_model" / name / clip
            ld.mkdir(parents=True, exist_ok=True)
            H, W = img.shape[:2]
            (ld / f"{p.stem}.txt").write_text("\n".join(to_yolo(c, b, W, H) for _, c, _, b in lst), encoding="utf-8")
        del det
        import torch; torch.cuda.empty_cache()

    frame_rows, box_rows = [], []
    tiles = defaultdict(list)
    stats = defaultdict(Counter)
    for split, clip, p in frames:
        img = cv2.imread(str(p)); H, W = img.shape[:2]
        pre = read_yolo(ROOT / "data/local" / clip / "labels" / f"{p.stem}.txt", W, H)
        clusters, cmp = analyse_frame(preds_all[str(p)], pre)
        cnt = Counter(cl["status"] for cl in clusters)
        reasons = []
        if cnt["D"]:
            reasons.append(f"{cnt['D']} box(es) seen by only 1 model")
        if cnt["CONFLICT"]:
            reasons.append(f"{cnt['CONFLICT']} box(es) in class conflict")
        if cmp["pre_unmatched"]:
            reasons.append(f"{cmp['pre_unmatched']} existing pre-label box(es) not confirmed by consensus")
        if cmp["consensus_not_in_prelabel"]:
            reasons.append(f"{cmp['consensus_not_in_prelabel']} consensus box(es) missing from existing pre-labels")
        model_dis = bool(cnt["D"] or cnt["CONFLICT"])
        pre_diff = bool(cmp["pre_unmatched"] or cmp["consensus_not_in_prelabel"])
        status = "review" if (model_dis or pre_diff) else ("high_3of3" if not cnt["A2"] else "high_2of3")
        stats[split][status] += 1
        stats["all"][status] += 1
        for cl in clusters:
            stats[split]["box_" + cl["status"]] += 1
            stats["all"]["box_" + cl["status"]] += 1
        ld = OUT / "labels" / clip; ld.mkdir(parents=True, exist_ok=True)
        cons = [cl for cl in clusters if cl["status"] in ("A3", "A2")]
        (ld / f"{p.stem}.txt").write_text("\n".join(to_yolo(cl["cls"], cl["rep"], W, H) for cl in cons), encoding="utf-8")
        for cl in clusters:
            b = cl["rep"]
            box_rows.append({"clip": clip, "split": split, "frame": p.stem, "class": CLASSES[cl["cls"]], "status": cl["status"],
                             "support": len(cl["models"]), "models": "+".join(MODELS[m][0] for m in sorted(cl["models"])),
                             "x1": round(b[0], 1), "y1": round(b[1], 1), "x2": round(b[2], 1), "y2": round(b[3], 1)})
        frame_rows.append({"clip": clip, "split": split, "frame": p.stem, "status": status,
                           "boxes_3of3": cnt["A3"], "boxes_2of3": cnt["A2"], "boxes_1of3": cnt["D"], "boxes_conflict": cnt["CONFLICT"],
                           "consensus_boxes": len(cons), "existing_prelabel_boxes": len(pre), **cmp,
                           "reasons": "; ".join(reasons)})
        tag = {"high_3of3": "OK 3/3", "high_2of3": "OK 2/3", "review": "REVIEW"}[status]
        header = f"{p.stem} [{split}] {tag}  3:{cnt['A3']} 2:{cnt['A2']} 1:{cnt['D']} X:{cnt['CONFLICT']}"
        tiles[(split, status)].append((p, clusters, pre, header))
        tiles[(split, "all")].append((p, clusters, pre, header))

    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    write_csv(OUT / "frames.csv", frame_rows)
    if box_rows:
        write_csv(OUT / "boxes.csv", box_rows)
    with open(OUT / "verdicts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "split", "frame", "status", "reasons", "verdict", "note"])
        for r in frame_rows:
            w.writerow([r["clip"], r["split"], r["frame"], r["status"], r["reasons"], "", ""])

    sheets = {}
    tr_dis = [t for t in tiles[("train", "review")]]
    sheets["train_review"] = make_sheets(tr_dis, "train_A_review", 4, 3, 480, 320)
    sheets["train_ok"] = make_sheets(tiles[("train", "high_3of3")] + tiles[("train", "high_2of3")], "train_A_high_agreement", 4, 3, 480, 320)
    sheets["val"] = make_sheets(tiles[("val", "all")], "val_B_all", 4, 3, 480, 320)
    sheets["test"] = make_sheets(tiles[("test", "all")], "test_C_all", 4, 3, 480, 320)
    pv = OUT / "previews"; pv.mkdir(exist_ok=True)
    for k, lst in sheets.items():
        if lst:
            im = cv2.imread(str(lst[0]))
            sc = min(1.0, 1800 / im.shape[1])
            cv2.imwrite(str(pv / f"{k}_{lst[0].stem}.jpg"), cv2.resize(im, None, fx=sc, fy=sc), [cv2.IMWRITE_JPEG_QUALITY, 88])

    d1, zone = d1_reference()
    summary = {"frames_total": len(frames), "by_split": {k: dict(v) for k, v in stats.items()},
               "models": model_info, "sheets": {k: [str(x) for x in v] for k, v in sheets.items()},
               "D1": d1, "zone_json": zone}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("duplicates removed per model:", dict(dup_removed))
    print(json.dumps(summary["by_split"], indent=2))
    print("D1:", d1)
    print("sheets:", {k: len(v) for k, v in sheets.items()})


if __name__ == "__main__":
    main()
