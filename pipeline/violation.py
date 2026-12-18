"""Temporal smoothing + violation state machine: one alert per worker per violation.

Per (track, violation type):
  evidence  +1 only for a CONFIRMED violation (conf >= min_violation_conf), -1 if compliant; unknown ('?') or
            low-confidence states give NO evidence and can never start or advance a timer
  smoothing sliding window (window_s) with on/off ratio hysteresis -> removes frame-level flicker
  timer     starts when smoothed violation AND the worker's foot point is inside the polygon zone;
            tolerates gaps up to max_gap_s; alert fires once when duration >= min_duration_s
  latch     no repeat alert until the worker has been compliant / outside the zone for rearm_s
  dedupe    if a track is reborn near where an already-alerted track just vanished (ID switch), suppress it
All times are in seconds on the VIDEO clock (frame_idx / fps), so results are reproducible offline.
"""
from collections import deque
from dataclasses import dataclass
import math

VIOLATIONS = {"no_helmet": ("helmet_state", "helmet_conf", "helmet"),
              "no_vest": ("vest_state", "vest_conf", "vest")}


def point_in_polygon(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < xin:
                inside = not inside
    return inside


@dataclass
class EngineConfig:
    min_duration_s: float = 3.0
    max_gap_s: float = 0.5
    rearm_s: float = 5.0
    window_s: float = 1.0           # sliding window for temporal smoothing
    on_ratio: float = 0.6
    off_ratio: float = 0.3
    min_window_frames: int = 3
    min_violation_conf: float = 0.45  # only CONFIRMED no_helmet/no_vest detections count as evidence
    hold_s: float = 0.3             # timer advances only if a confirmed violation was seen this recently
    max_unknown_s: float = 1.0
    dedupe_window_s: float = 5.0
    dedupe_radius_px: float = 150.0
    prune_after_s: float = 12.0


class _Viol:
    __slots__ = ("hist", "on", "last_viol_t", "active_since", "last_active_t", "accum", "alerted", "clear_since")

    def __init__(self):
        self.hist = deque()
        self.on = False
        self.last_viol_t = -1e9
        self.accum = 0.0
        self.active_since = None
        self.last_active_t = None
        self.alerted = False
        self.clear_since = None


class _Track:
    def __init__(self, tid, t, foot):
        self.tid, self.first_t, self.first_foot = tid, t, foot
        self.last_t, self.last_foot = t, foot
        self.v = {k: _Viol() for k in VIOLATIONS}


class ViolationEngine:
    def __init__(self, polygon, zone_name="zone", cfg=None):
        self.poly = [tuple(p) for p in polygon]
        self.zone_name = zone_name
        self.cfg = cfg or EngineConfig()
        self.tracks = {}
        self.n_alerts = 0
        self.suppressed = []

    # ---- helpers ----
    def _evidence(self, person, vtype):
        skey, ckey, ok_state = VIOLATIONS[vtype]
        s = person.get(skey, "unknown")
        c = float(person.get(ckey, 0.0))
        if s == vtype and c >= self.cfg.min_violation_conf:
            return 1      # confirmed violation
        if s == ok_state:
            return -1     # compliant
        return None       # unknown ('?') or low-confidence: no evidence, cannot start/advance a timer

    def _is_dup(self, tr, vtype):
        c = self.cfg
        for o in self.tracks.values():
            if o.tid == tr.tid or not o.v[vtype].alerted:
                continue
            ended_before_birth = o.last_t <= tr.first_t + 0.5
            recent = tr.first_t - o.last_t <= c.dedupe_window_s
            near = math.dist(o.last_foot, tr.first_foot) <= c.dedupe_radius_px
            if ended_before_birth and recent and near:
                return True
        return False

    # ---- main update ----
    def update(self, t, people):
        """people: list of dicts with track_id, bbox (xyxy), helmet_state/conf, vest_state/conf."""
        c = self.cfg
        alerts = []
        for p in people:
            tid = int(p["track_id"])
            x1, y1, x2, y2 = p["bbox"]
            foot = ((x1 + x2) / 2.0, float(y2))
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = _Track(tid, t, foot)
            tr.last_t, tr.last_foot = t, foot
            in_zone = point_in_polygon(foot, self.poly)
            for vtype in VIOLATIONS:
                v = tr.v[vtype]
                e = self._evidence(p, vtype)
                if e is not None:
                    v.hist.append((t, e))
                    if e == 1:
                        v.last_viol_t = t
                while v.hist and t - v.hist[0][0] > c.window_s:
                    v.hist.popleft()
                n = len(v.hist)
                if n >= c.min_window_frames:
                    ratio = sum(1 for _, x in v.hist if x == 1) / n
                    if not v.on and ratio >= c.on_ratio:
                        v.on = True
                    elif v.on and ratio <= c.off_ratio:
                        v.on = False
                if v.on and t - v.last_viol_t > c.max_unknown_s:
                    v.on = False
                violating = v.on and in_zone and (t - v.last_viol_t) <= c.hold_s
                if violating:
                    if v.active_since is None or (t - v.last_active_t) > c.max_gap_s:
                        v.active_since, v.accum = t, 0.0
                    else:
                        v.accum += t - v.last_active_t
                    v.last_active_t = t
                    v.clear_since = None
                else:
                    if v.alerted:
                        if v.clear_since is None:
                            v.clear_since = t
                        if t - v.clear_since >= c.rearm_s:
                            v.alerted, v.active_since, v.accum = False, None, 0.0
                    elif v.active_since is not None and (t - v.last_active_t) > c.max_gap_s:
                        v.active_since, v.accum = None, 0.0
                if violating and not v.alerted and v.active_since is not None \
                        and v.accum >= c.min_duration_s - 1e-6:
                    v.alerted = True
                    if self._is_dup(tr, vtype):
                        self.suppressed.append({"type": vtype, "track_id": tid, "time_s": t})
                        continue
                    self.n_alerts += 1
                    alerts.append({
                        "alert_id": self.n_alerts, "type": vtype, "track_id": tid,
                        "time_s": round(t, 3), "violation_start_s": round(v.active_since, 3),
                        "duration_s": round(v.accum, 3), "zone": self.zone_name,
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "foot": [float(foot[0]), float(foot[1])],
                    })
        # forget long-gone tracks
        for tid in [k for k, o in self.tracks.items() if t - o.last_t > c.prune_after_s]:
            del self.tracks[tid]
        return alerts

    def display(self, tid, t):
        """Per-track status for overlays: {vtype: {"on","elapsed","alerted"}}."""
        tr = self.tracks.get(int(tid))
        res = {}
        for vtype in VIOLATIONS:
            if tr is None:
                res[vtype] = {"on": False, "elapsed": 0.0, "alerted": False}
                continue
            v = tr.v[vtype]
            el = v.accum if (v.active_since is not None and v.last_active_t is not None
                                          and t - v.last_active_t <= self.cfg.max_gap_s) else 0.0
            res[vtype] = {"on": v.on, "elapsed": el, "alerted": v.alerted}
        return res
