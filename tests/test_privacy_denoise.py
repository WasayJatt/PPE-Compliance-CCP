import os, numpy as np
from pipeline.privacy import estimate_noise_sigma, auto_denoise_frame, purge_expired_snapshots

def test_purge_expired_snapshots(tmp_path):
    now = 1_750_000_000.0
    old_ts, fresh_ts = now - 31 * 86400.0, now - 5 * 86400.0
    old_jpg = tmp_path / "a1.jpg"
    old_png = tmp_path / "sub" / "a2.png"; old_png.parent.mkdir()
    fresh_jpg = tmp_path / "a3.jpg"
    old_txt = tmp_path / "keep.txt"
    for p in (old_jpg, old_png, fresh_jpg, old_txt): p.write_bytes(b"x")
    for p in (old_jpg, old_png, old_txt): os.utime(p, (old_ts, old_ts))
    os.utime(fresh_jpg, (fresh_ts, fresh_ts))
    assert purge_expired_snapshots(tmp_path, retention_days=30, now=now) == 2
    assert not old_jpg.exists() and not old_png.exists() and fresh_jpg.exists() and old_txt.exists()

def test_purge_missing_dir(tmp_path):
    assert purge_expired_snapshots(tmp_path / "none", retention_days=30) == 0

def test_noise_sigma_and_auto_denoise():
    y, x = np.mgrid[0:240, 0:320]
    clean = np.stack([(x * 0.7).astype(np.uint8), (y * 0.9).astype(np.uint8), ((x + y) * 0.4).astype(np.uint8)], -1)
    noisy = np.clip(clean.astype(np.float32) + np.random.default_rng(42).normal(0, 25.0, clean.shape), 0, 255).astype(np.uint8)
    assert estimate_noise_sigma(clean) < 3.0 and estimate_noise_sigma(noisy) > 15.0
    out_c = auto_denoise_frame(clean, sigma_thresh=10.0)
    assert out_c is clean and out_c.shape == clean.shape and out_c.dtype == clean.dtype
    out_n = auto_denoise_frame(noisy, sigma_thresh=10.0)
    assert out_n is not noisy and out_n.shape == noisy.shape and out_n.dtype == noisy.dtype
    assert estimate_noise_sigma(out_n) < estimate_noise_sigma(noisy) * 0.5
