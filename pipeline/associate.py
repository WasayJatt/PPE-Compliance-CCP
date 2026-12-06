"""PPE-to-person association (box-overlap rule, optional pose-region variant).

Each helmet/no_helmet ("head" group) and vest/no_vest ("torso" group) detection is assigned to AT MOST ONE
person, and each person receives AT MOST ONE detection per group. The assignment is a global one-to-one
(Hungarian) problem, which is what resolves overlapping workers: a helmet that lies inside two person boxes
goes to the person whose head region fits it best, and the other person is free to take the other helmet.

score(ppe, person) = IoA * position_prior * detection_confidence
  IoA            = intersection area / PPE box area  (how much of the PPE lies inside the person box)
  position_prior = Gaussian on the PPE centre: expected vertical band (head: top of box, torso: middle)
                   and horizontal offset from the person's centre line.
With pose regions (keypoints), IoA and the prior are computed against the head/torso region instead.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

GROUPS = {
    "head": ("helmet", "no_helmet"),
    "torso": ("vest", "no_vest"),
}
# expected relative vertical centre (fraction of person height from top) and spread, per group
BAND = {"head": (0.10, 0.14), "torso": (0.42, 0.20)}
SIGMA_X = {"head": 0.30, "torso": 0.40}


def ioa_matrix(a, b):
    """a: (N,4), b: (M,4) xyxy. Returns (N,M): intersection / area(a)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 1e-6, None) * np.clip(a[:, 3] - a[:, 1], 1e-6, None)
    return inter / area_a[:, None]


def _box_rule_scores(ppe_boxes, person_boxes, group):
    ioa = ioa_matrix(ppe_boxes, person_boxes)                      # (R,P)
    y0, sy = BAND[group]
    sx = SIGMA_X[group]
    pb = np.asarray(person_boxes, float).reshape(-1, 4)
    qb = np.asarray(ppe_boxes, float).reshape(-1, 4)
    ph = np.clip(pb[:, 3] - pb[:, 1], 1e-6, None)[None, :]
    pw = np.clip(pb[:, 2] - pb[:, 0], 1e-6, None)[None, :]
    pcx = ((pb[:, 0] + pb[:, 2]) / 2)[None, :]
    cx = ((qb[:, 0] + qb[:, 2]) / 2)[:, None]
    cy = ((qb[:, 1] + qb[:, 3]) / 2)[:, None]
    rel_y = (cy - pb[:, 1][None, :]) / ph
    dx = (cx - pcx) / pw
    prior = np.exp(-0.5 * ((rel_y - y0) / sy) ** 2) * np.exp(-0.5 * (dx / sx) ** 2)
    return ioa, prior


def _region_scores(ppe_boxes, regions, group):
    """regions: list (len P) of xyxy or None. Score PPE against a keypoint-derived region."""
    qb = np.asarray(ppe_boxes, float).reshape(-1, 4)
    R, P = len(qb), len(regions)
    ioa = np.zeros((R, P))
    prior = np.zeros((R, P))
    for j, reg in enumerate(regions):
        if reg is None:
            continue
        reg = np.asarray(reg, float)
        w, h = max(reg[2] - reg[0], 1e-6), max(reg[3] - reg[1], 1e-6)
        grown = reg + np.array([-0.25 * w, -0.25 * h, 0.25 * w, 0.25 * h])
        ioa[:, j] = ioa_matrix(qb, grown[None, :])[:, 0]
        rc = np.array([(reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2])
        qc = np.stack([(qb[:, 0] + qb[:, 2]) / 2, (qb[:, 1] + qb[:, 3]) / 2], 1)
        d = np.linalg.norm(qc - rc[None, :], axis=1) / (0.6 * max(w, h))
        prior[:, j] = np.exp(-0.5 * d ** 2)
    return ioa, prior


def associate(person_boxes, ppe, regions=None, min_ioa=0.5, min_score=0.10):
    """
    person_boxes: (P,4) xyxy tracked persons.
    ppe: dict class_name -> (boxes (N,4), conf (N,)) for helmet/no_helmet/vest/no_vest.
    regions: optional dict {"head": [box|None]*P, "torso": [box|None]*P} from pose keypoints.
    Returns list (len P) of dicts: helmet_state/helmet_conf/vest_state/vest_conf
    (state in {"helmet","no_helmet","unknown"} / {"vest","no_vest","unknown"}).
    """
    pb = np.asarray(person_boxes, float).reshape(-1, 4)
    out = [{"helmet_state": "unknown", "helmet_conf": 0.0,
            "vest_state": "unknown", "vest_conf": 0.0} for _ in range(len(pb))]
    if len(pb) == 0:
        return out
    for group, names in GROUPS.items():
        rows_box, rows_conf, rows_cls = [], [], []
        for n in names:
            if n in ppe and ppe[n] is not None and len(ppe[n][0]):
                b, c = ppe[n]
                for bi, ci in zip(np.asarray(b, float).reshape(-1, 4), np.asarray(c, float).reshape(-1)):
                    rows_box.append(bi); rows_conf.append(ci); rows_cls.append(n)
        if not rows_box:
            continue
        rb = np.stack(rows_box)
        rc = np.array(rows_conf)
        if regions is not None and group in regions:
            ioa, prior = _region_scores(rb, regions[group], group)
            # persons without a region fall back to the box rule
            fb = [j for j, r in enumerate(regions[group]) if r is None]
            if fb:
                ioa_f, prior_f = _box_rule_scores(rb, pb[fb], group)
                ioa[:, fb], prior[:, fb] = ioa_f, prior_f
            # in region mode, also require the PPE to be inside the person box
            inside = ioa_matrix(rb, pb)
            ioa = np.where(inside >= min_ioa, ioa, 0.0)
            gate = 0.3
        else:
            ioa, prior = _box_rule_scores(rb, pb, group)
            gate = min_ioa
        score = ioa * prior * rc[:, None]
        score[ioa < gate] = 0.0
        r_idx, p_idx = linear_sum_assignment(-score)
        for r, p in zip(r_idx, p_idx):
            if score[r, p] < min_score:
                continue
            state, conf = rows_cls[r], float(rc[r])
            key = "helmet" if group == "head" else "vest"
            out[p][f"{key}_state"] = state
            out[p][f"{key}_conf"] = conf
    return out
