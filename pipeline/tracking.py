"""Person tracker using Ultralytics' own ByteTrack / BoT-SORT implementations through one common interface.
Tracking is done on the `person` class only; PPE is attached to tracked persons afterwards (association)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class _TrackerDets:
    """Minimal results-like object that Ultralytics' trackers expect."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float).reshape(-1)
        self.cls = np.asarray(cls, float).reshape(-1)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _TrackerDets(self.xyxy[idx], self.conf[idx], self.cls[idx])


def build_tracker(cls, args, frame_rate):
    """Old Ultralytics (<=8.3) trackers take frame_rate and scale track_buffer by fps/30; 8.4.x removed the
    argument, so we detect the signature and apply the same scaling ourselves."""
    import inspect
    if "frame_rate" in inspect.signature(cls.__init__).parameters:
        return cls(args, frame_rate=int(frame_rate))
    t = cls(args)
    buf = max(1, int(round(frame_rate / 30.0 * float(getattr(args, "track_buffer", 30)))))
    for attr in ("max_frames_lost", "max_time_lost"):
        if hasattr(t, attr):
            setattr(t, attr, buf)
    return t


class PersonTracker:
    def __init__(self, name="bytetrack", fps=25.0, overrides=None):
        import yaml
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        self.name = name.lower()
        base = yaml.safe_load(open(check_yaml(f"{self.name}.yaml"), encoding="utf-8"))
        ov_path = Path(overrides) if overrides else ROOT / "configs" / f"{self.name}.yaml"
        if ov_path.exists():
            base.update(yaml.safe_load(open(ov_path, encoding="utf-8")) or {})
        self.cfg = base
        args = IterableSimpleNamespace(**base)
        fr = int(round(fps))
        if self.name == "bytetrack":
            from ultralytics.trackers.byte_tracker import BYTETracker
            self.t = build_tracker(BYTETracker, args, fr)
        elif self.name == "botsort":
            from ultralytics.trackers.bot_sort import BOTSORT
            self.t = build_tracker(BOTSORT, args, fr)
        else:
            raise ValueError("tracker must be 'bytetrack' or 'botsort'")
        try:
            self.t.reset()
        except Exception:
            pass

    def update(self, boxes, conf, frame):
        """Returns (M,6): x1,y1,x2,y2,track_id,conf."""
        det = _TrackerDets(boxes, conf, np.zeros(len(np.asarray(conf).reshape(-1))))
        out = self.t.update(det, frame)
        if out is None or len(out) == 0:
            return np.zeros((0, 6))
        out = np.asarray(out, float)
        return out[:, [0, 1, 2, 3, 4, 5]]
