"""Thin detector wrapper (Ultralytics YOLO or RT-DETR) returning per-class boxes with per-class thresholds."""
import json
from pathlib import Path
import numpy as np

CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
DEFAULT_THR = {"person": 0.30, "helmet": 0.25, "no_helmet": 0.20, "vest": 0.25, "no_vest": 0.20}


def load_thresholds(path=None):
    thr = dict(DEFAULT_THR)
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data.get("thresholds"), dict):      # file written by scripts/tune_thresholds.py
            data = data["thresholds"]
        thr.update({k: float(v) for k, v in data.items() if k in DEFAULT_THR})
    return thr


def default_device():
    import os
    if os.environ.get("CCP_DEVICE"):
        d = os.environ["CCP_DEVICE"]
        return int(d) if d.isdigit() else d
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_model(weights, arch=None):
    from ultralytics import YOLO, RTDETR
    arch = (arch or ("rtdetr" if "rtdetr" in str(weights).lower() else "yolo")).lower()
    return RTDETR(str(weights)) if arch == "rtdetr" else YOLO(str(weights))


class Dets:
    """Detections of one frame: xyxy (N,4), conf (N,), names (N,) strings."""

    def __init__(self, xyxy, conf, names):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float).reshape(-1)
        self.names = np.asarray(names, dtype=object).reshape(-1)

    def get(self, name):
        m = self.names == name
        return self.xyxy[m], self.conf[m]


class Detector:
    def __init__(self, weights, imgsz=640, device=None, half=True, thresholds=None, iou=0.6, arch=None):
        self.model = load_model(weights, arch)
        self.names = self.model.names
        self.imgsz, self.iou = imgsz, iou
        self.device = default_device() if device is None else device
        self.half = bool(half) and self.device != "cpu"
        self.thr = thresholds or dict(DEFAULT_THR)
        self.min_conf = min(self.thr.values())
        missing = [c for c in CLASSES if c not in set(self.names.values())]
        if missing:
            print(f"[warn] model is missing classes: {missing} (has {list(self.names.values())})")
        self.last_speed = {}

    def __call__(self, frame_bgr):
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.min_conf, iou=self.iou,
                               half=self.half, device=self.device, verbose=False)[0]
        self.last_speed = dict(r.speed) if hasattr(r, "speed") else {}
        b = r.boxes
        if b is None or len(b) == 0:
            return Dets(np.zeros((0, 4)), np.zeros(0), np.array([], dtype=object))
        xyxy = b.xyxy.cpu().numpy()
        conf = b.conf.cpu().numpy()
        names = np.array([self.names[int(i)] for i in b.cls.cpu().numpy()], dtype=object)
        keep = np.array([c >= self.thr.get(n, self.min_conf) for n, c in zip(names, conf)], bool)
        return Dets(xyxy[keep], conf[keep], names[keep])
