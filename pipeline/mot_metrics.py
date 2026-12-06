"""Minimal CLEAR-MOT + IDF1 implementation (no external dependency).
MOTA = 1 - (FN + FP + IDSW) / GT ; IDF1 via one-to-one trajectory matching (Ristani et al.).
Boxes are matched with IoU >= iou_thr (default 0.5). Frames are 1-based like MOTChallenge/CVAT files.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def load_mot_txt(path):
    """MOT format: frame,id,x,y,w,h,conf/flag,... -> {frame: (ids[N], xyxy[N,4])}"""
    rows = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            fr, tid = int(float(parts[0])), int(float(parts[1]))
            x, y, w, h = map(float, parts[2:6])
            if len(parts) > 6 and parts[6].strip() not in ("", "nan") and float(parts[6]) == 0:
                continue  # ignored GT row
            rows[fr].append((tid, x, y, x + w, y + h))
    return {fr: (np.array([r[0] for r in v]), np.array([r[1:] for r in v], float)) for fr, v in rows.items()}


def save_mot_txt(path, frames):
    """frames: {frame(1-based): list of (id, x1,y1,x2,y2,conf)}"""
    with open(path, "w", encoding="utf-8") as f:
        for fr in sorted(frames):
            for tid, x1, y1, x2, y2, conf in frames[fr]:
                f.write(f"{fr},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{conf:.3f},-1,-1,-1\n")


def evaluate(gt, pred, iou_thr=0.5):
    empty = (np.array([], int), np.zeros((0, 4)))
    frames = sorted(set(gt) | set(pred))
    last_match, pair_cnt = {}, defaultdict(int)
    gt_len, hy_len, matched_frames = defaultdict(int), defaultdict(int), defaultdict(int)
    tp = fn = fp = idsw = n_gt = n_hyp = 0
    iou_sum = 0.0
    for f in frames:
        g_ids, g_box = gt.get(f, empty)
        h_ids, h_box = pred.get(f, empty)
        n_gt += len(g_ids); n_hyp += len(h_ids)
        for g in g_ids: gt_len[int(g)] += 1
        for h in h_ids: hy_len[int(h)] += 1
        if len(g_ids) == 0:
            fp += len(h_ids); continue
        if len(h_ids) == 0:
            fn += len(g_ids); continue
        iou = iou_matrix(g_box, h_box)
        valid = iou >= iou_thr
        for i, j in zip(*np.nonzero(valid)):
            pair_cnt[(int(g_ids[i]), int(h_ids[j]))] += 1
        h_index = {int(h): j for j, h in enumerate(h_ids)}
        matched, used_j = {}, set()
        for i, g in enumerate(g_ids):                       # keep previous correspondences first
            h = last_match.get(int(g))
            if h is not None and h in h_index and valid[i, h_index[h]]:
                matched[i] = h_index[h]; used_j.add(h_index[h])
        rem_i = [i for i in range(len(g_ids)) if i not in matched]
        rem_j = [j for j in range(len(h_ids)) if j not in used_j]
        if rem_i and rem_j:
            sub = iou[np.ix_(rem_i, rem_j)]
            cost = np.where(sub >= iou_thr, 1.0 - sub, 1e6)
            for a, b in zip(*linear_sum_assignment(cost)):
                if sub[a, b] >= iou_thr:
                    matched[rem_i[a]] = rem_j[b]
        for i, j in matched.items():
            g, h = int(g_ids[i]), int(h_ids[j])
            if g in last_match and last_match[g] != h:
                idsw += 1
            last_match[g] = h
            iou_sum += iou[i, j]
            matched_frames[g] += 1
        tp += len(matched); fn += len(g_ids) - len(matched); fp += len(h_ids) - len(matched)

    gids, hids = sorted(gt_len), sorted(hy_len)
    idtp = 0
    if gids and hids:
        M = np.zeros((len(gids), len(hids)))
        gi = {g: i for i, g in enumerate(gids)}; hi = {h: j for j, h in enumerate(hids)}
        for (g, h), c in pair_cnt.items():
            M[gi[g], hi[h]] = c
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    idfn, idfp = n_gt - idtp, n_hyp - idtp
    mt = sum(1 for g in gids if matched_frames[g] / gt_len[g] >= 0.8)
    ml = sum(1 for g in gids if matched_frames[g] / gt_len[g] < 0.2)
    return {
        "MOTA": 1.0 - (fn + fp + idsw) / max(n_gt, 1),
        "MOTP_iou": iou_sum / max(tp, 1),
        "IDF1": 2 * idtp / max(2 * idtp + idfp + idfn, 1),
        "IDP": idtp / max(idtp + idfp, 1), "IDR": idtp / max(idtp + idfn, 1),
        "ID_switches": idsw, "FP": fp, "FN": fn, "TP": tp,
        "GT_dets": n_gt, "Hyp_dets": n_hyp, "GT_tracks": len(gids), "Hyp_tracks": len(hids),
        "MostlyTracked": mt, "MostlyLost": ml,
    }
