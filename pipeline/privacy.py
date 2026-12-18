"""Privacy: blur the face / head region of people BEFORE any image is written to disk.
Layer 1: upper head_frac (35 %) of every person box is pixelated + Gaussian-blurred (works with helmets, side
views, small heads). Layer 2: OpenCV Haar frontal-face cascade blurs any other visible face in the image."""
from pathlib import Path
import cv2

_CASCADE = None


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        try:
            cc = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
            _CASCADE = cc if not cc.empty() else False
        except Exception:
            _CASCADE = False
    return _CASCADE or None


def blur_region(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)), interpolation=cv2.INTER_LINEAR)
    roi[:] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(x2 - x1, y2 - y1) // 4) | 1)
    roi[:] = cv2.GaussianBlur(roi, (k, k), 0)
    return True


def head_region(box, frac=0.35):
    x1, y1, x2, y2 = [float(v) for v in box]
    return x1, y1, x2, y1 + frac * (y2 - y1)


def blur_faces(img, person_boxes=(), head_frac=0.35, use_cascade=True):
    """Returns (blurred copy, number of regions blurred). person_boxes: xyxy in img coordinates."""
    out = img.copy()
    n = sum(int(blur_region(out, *head_region(b, head_frac))) for b in person_boxes)
    cc = _cascade() if use_cascade else None
    if cc is not None:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        for (x, y, w, h) in cc.detectMultiScale(g, 1.1, 4, minSize=(16, 16)):
            n += int(blur_region(out, x - 0.1 * w, y - 0.1 * h, x + 1.1 * w, y + 1.1 * h))
    return out, n


def clahe_enhance(img, clip=2.0, tiles=8):
    """Low-light mitigation: CLAHE on the L channel in LAB space."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
import time as _time
from datetime import datetime as _dt
import numpy as _np

_LAP_K = _np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=_np.float32)
_IMG_EXTS = {".jpg", ".jpeg", ".png"}


def estimate_noise_sigma(frame):
    """Fast high-pass Laplacian/MAD noise sigma estimator on luma (Immerkaer 1996)."""
    if frame is None or frame.size == 0:
        return 0.0
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if min(g.shape[:2]) >= 480:
        g = g[::2, ::2]
    resp = cv2.filter2D(g.astype(_np.float32), cv2.CV_32F, _LAP_K)
    return float(_np.median(_np.abs(resp)) / (0.67448975 * 6.0))


def auto_denoise_frame(frame, sigma_thresh=10.0):
    """Auto-switched real-time denoiser: 3x3 median + lightweight bilateral only when sigma >= sigma_thresh."""
    if frame is None or frame.size == 0:
        return frame
    if estimate_noise_sigma(frame) < sigma_thresh:
        return frame
    med = cv2.medianBlur(frame, 3)
    return cv2.bilateralFilter(med, d=5, sigmaColor=50, sigmaSpace=50)


def purge_expired_snapshots(snapshot_dir, retention_days=30, now=None):
    """Delete .jpg/.jpeg/.png snapshots older than retention_days. Ignores non-image files."""
    root = Path(snapshot_dir)
    if not root.exists():
        return 0
    now_ts = _time.time() if now is None else (now.timestamp() if isinstance(now, _dt) else float(now))
    cutoff = now_ts - float(retention_days) * 86400.0
    deleted = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in _IMG_EXTS:
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    deleted += 1
            except OSError:
                pass
    return deleted
