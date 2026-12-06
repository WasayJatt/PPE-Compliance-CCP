"""Optional bonus: derive head / torso regions from COCO pose keypoints (pretrained yolo11*-pose, no training).
Regions replace the fixed box-ratio prior in pipeline.associate for overlapping / crowded workers."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .mot_metrics import iou_matrix
from .detector import default_device


def head_region(kp, thr=0.3):
    pts = kp[:5][kp[:5, 2] >= thr]
    if len(pts) < 2:
        return None
    x1, y1, x2, y2 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    hw = max(x2 - x1, 8.0)
    hh = max(y2 - y1, 0.6 * hw)
    cx = (x1 + x2) / 2
    return [cx - 0.9 * hw, y1 - 1.0 * hh, cx + 0.9 * hw, y2 + 0.4 * hh]


def torso_region(kp, thr=0.3):
    sh = kp[[5, 6]]
    sh = sh[sh[:, 2] >= thr]
    if len(sh) < 2:
        return None
    sx1, sx2 = sh[:, 0].min(), sh[:, 0].max()
    sy = sh[:, 1].mean()
    w = max(sx2 - sx1, 8.0)
    hp = kp[[11, 12]]
    hp = hp[hp[:, 2] >= thr]
    hy = hp[:, 1].mean() if len(hp) else sy + 1.3 * w
    xs = [sx1, sx2] + (list(hp[:, 0]) if len(hp) else [])
    return [min(xs) - 0.1 * w, sy - 0.15 * w, max(xs) + 0.1 * w, hy]


class PoseRegions:
    def __init__(self, weights="yolo11s-pose.pt", imgsz=640, device=None, half=True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.device = default_device() if device is None else device
        self.half = bool(half) and self.device != "cpu"

    def __call__(self, frame, person_boxes):
        pb = np.asarray(person_boxes, float).reshape(-1, 4)
        res = {"head": [None] * len(pb), "torso": [None] * len(pb)}
        if len(pb) == 0:
            return res
        r = self.model.predict(frame, imgsz=self.imgsz, conf=0.25, half=self.half, device=self.device,
                               verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return res
        kps = r.keypoints.data.cpu().numpy()
        iou = iou_matrix(pb, r.boxes.xyxy.cpu().numpy())
        rows, cols = linear_sum_assignment(-iou)
        for i, j in zip(rows, cols):
            if iou[i, j] >= 0.3:
                res["head"][i] = head_region(kps[j])
                res["torso"][i] = torso_region(kps[j])
        return res
