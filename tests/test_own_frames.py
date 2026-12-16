import csv, importlib.util, json, tempfile, zipfile
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


add_clip, extract_frames, cvat_tools, eval_alerts = (_load(n) for n in ("add_clip", "extract_frames", "cvat_tools", "eval_alerts"))


def _video(path, fps=30, seconds=4, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(fps * seconds):
        w.write(np.full((size[1], size[0], 3), (i * 2) % 250, np.uint8))
    w.release()


def test_add_clip_and_extract_frames():
    root = Path(tempfile.mkdtemp())
    src = root / "src.avi"
    _video(src)
    add_clip.main(["--src", str(src), "--name", "t1", "--role", "train", "--start", "1", "--duration", "2",
                   "--url", "http://x", "--licence", "CC0"], root=root)
    out = root / "data" / "local" / "raw_clips" / "t1.mp4"
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 25) < 0.5
    assert 48 <= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 50 and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 120
    rows = list(csv.DictReader(open(root / "docs" / "footage_sources.csv")))
    assert rows[0]["clip"] == "t1" and rows[0]["licence"] == "CC0"
    extract_frames.main(["--clip", "t1", "--count", "5"], root=root)
    imgs = sorted((root / "data" / "local" / "t1" / "images").glob("*.jpg"))
    assert len(imgs) == 5 and len({p.stem for p in imgs}) == 5
    # corrected labels must not be overwritten by accident
    (root / "data" / "local" / "t1" / "labels" / f"{imgs[0].stem}.txt").write_text("0 0.5 0.5 0.2 0.2")
    try:
        extract_frames.main(["--clip", "t1", "--count", "5"], root=root)
        raise AssertionError("should have refused to overwrite labels")
    except SystemExit as e:
        assert "already contains labels" in str(e)


def test_missing_video_stops_with_clear_message():
    root = Path(tempfile.mkdtemp())
    for fn, args in ((extract_frames.main, ["--clip", "nope", "--count", "3"]),
                     (add_clip.main, ["--src", str(root / "x.mp4"), "--name", "n", "--role", "demo"])):
        try:
            fn(args, root=root)
            raise AssertionError("expected SystemExit")
        except SystemExit as e:
            assert "cannot open" in str(e)


def test_cvat_roundtrip_matches_classes_by_name():
    root = Path(tempfile.mkdtemp())
    for clip in ("c1", "c2"):
        d = root / "data" / "local" / clip
        (d / "images").mkdir(parents=True); (d / "labels").mkdir()
        for i in range(2):
            cv2.imwrite(str(d / "images" / f"{clip}_{i:06d}.jpg"), np.zeros((20, 20, 3), np.uint8))
            (d / "labels" / f"{clip}_{i:06d}.txt").write_text("0 0.5 0.5 0.4 0.4")   # pre-label: person
    out = cvat_tools.export(["c1", "c2"], "task1", root)
    with zipfile.ZipFile(out / "annotations.zip") as z:
        names = z.namelist()
        assert "obj.names" in names and "train.txt" in names and "obj_train_data/c1_000000.txt" in names
        assert z.read("obj.names").decode().split() == cvat_tools.CLASSES
    assert len(zipfile.ZipFile(out / "images.zip").namelist()) == 4
    # a CVAT export whose label order differs from ours: no_vest=0 person=1 helmet=2 vest=3 no_helmet=4
    exp = root / "cvat_export.zip"
    with zipfile.ZipFile(exp, "w") as z:
        z.writestr("obj.names", "no_vest\nperson\nhelmet\nvest\nno_helmet\n")
        z.writestr("train.txt", "")
        z.writestr("obj_train_data/c1_000000.txt", "1 0.5 0.5 0.4 0.8\n4 0.5 0.2 0.1 0.1\n")
        z.writestr("obj_train_data/c1_000001.txt", "0 0.5 0.6 0.3 0.3\n")
        z.writestr("obj_train_data/c2_000000.txt", "")
        z.writestr("obj_train_data/c2_000001.txt", "3 0.5 0.5 0.2 0.3\n")
    try:
        cvat_tools.import_zip(exp, ["c1", "c2"], root)      # all files present -> fine
    except SystemExit:
        raise AssertionError("import should succeed")
    lab = lambda c, i: (root / "data" / "local" / c / "labels" / f"{c}_{i:06d}.txt").read_text().splitlines()
    assert lab("c1", 0) == ["0 0.500000 0.500000 0.400000 0.800000", "2 0.500000 0.200000 0.100000 0.100000"]
    assert lab("c1", 1) == ["4 0.500000 0.600000 0.300000 0.300000"] and lab("c2", 0) == [] and lab("c2", 1)[0].startswith("3 ")
    assert (root / "data" / "local" / "c1" / "labels_prelabel" / "c1_000000.txt").read_text().startswith("0 0.5")
    # a zip with frames missing must be rejected unless --empty-ok
    bad = root / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("obj.names", "person\nhelmet\nno_helmet\nvest\nno_vest\n")
        z.writestr("obj_train_data/c1_000000.txt", "0 0.5 0.5 0.1 0.1")
    try:
        cvat_tools.import_zip(bad, ["c1", "c2"], root)
        raise AssertionError("should have refused")
    except SystemExit as e:
        assert "no label file" in str(e)
    # unknown label names are rejected with advice
    worse = root / "worse.zip"
    with zipfile.ZipFile(worse, "w") as z:
        z.writestr("obj.names", "human\nhat\n")
        z.writestr("obj_train_data/c1_000000.txt", "0 0.5 0.5 0.1 0.1")
    try:
        cvat_tools.import_zip(worse, ["c1"], root, empty_ok=True)
        raise AssertionError("should have refused")
    except SystemExit as e:
        assert "Rename the labels" in str(e)


def test_alert_scoring():
    ev = [{"type": "no_helmet", "start_s": 10, "end_s": 20}, {"type": "no_helmet", "start_s": 30, "end_s": 31.5},
          {"type": "no_vest", "start_s": 40, "end_s": 50}]
    al = [{"type": "no_helmet", "time_s": 13.2}, {"type": "no_helmet", "time_s": 15.0}, {"type": "no_vest", "time_s": 55.0}]
    r = eval_alerts.score(al, ev)
    assert (r["expected_events"], r["detected"], r["missed"]) == (2, 1, 1)
    assert (r["duplicate_alerts"], r["false_alerts"], r["short_events"], r["short_events_correctly_silent"]) == (1, 1, 1, 1)
    assert abs(r["mean_delay_s"] - 0.2) < 1e-9 and r["recall"] == 0.5
    # a perfect run
    r2 = eval_alerts.score([{"type": "no_helmet", "time_s": 13.1}, {"type": "no_vest", "time_s": 43.1}], [ev[0], ev[2]])
    assert r2["recall"] == 1.0 and r2["precision"] == 1.0 and r2["false_alerts"] == 0 and r2["duplicate_alerts"] == 0


def test_prepare_clips_batch_continues_after_a_bad_row():
    prepare_clips = _load("prepare_clips")
    root = Path(tempfile.mkdtemp())
    for i in (1, 2):
        _video(root / f"v{i}.avi", seconds=8)
    with open(root / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "name", "role", "start", "duration", "frames", "url", "site", "licence", "author"])
        w.writerow([str(root / "v1.avi"), "A1", "train", "0", "", "", "http://a", "S", "CC0", "x"])
        w.writerow([str(root / "missing.mp4"), "A2", "train", "0", "", "", "", "", "", ""])      # bad path
        w.writerow([str(root / "v2.avi"), "C1", "test", "1", "5", "4", "http://c", "S", "CC0", "y"])
        w.writerow([str(root / "v2.avi"), "D1", "demo", "0", "", "", "http://d", "S", "CC0", "z"])
    prepare_clips.main(["--csv", str(root / "clips.csv")], root=root)
    local = root / "data" / "local"
    assert len(list((local / "A1" / "images").glob("*.jpg"))) == 4          # 8 s -> one frame per 2 s
    assert len(list((local / "C1" / "images").glob("*.jpg"))) == 4          # explicit count
    assert not (local / "D1" / "images").exists()                           # demo clips are not framed
    assert (local / "raw_clips" / "D1.mp4").exists() and not (local / "raw_clips" / "A2.mp4").exists()
    prepare_clips.main(["--csv", str(root / "clips.csv")], root=root)       # re-run is safe
    assert len(list((local / "A1" / "images").glob("*.jpg"))) == 4
    assert len(list(csv.DictReader(open(root / "docs" / "footage_sources.csv")))) == 3


def _bg(seed=0, size=(240, 320)):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 255, (*size, 3), dtype=np.uint8), (0, 0), 3)
    return cv2.normalize(img, None, 30, 220, cv2.NORM_MINMAX)


def _scene_video(path, pan=False, seconds=6, fps=25):
    bg = _bg()
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
    for i in range(seconds * fps):
        f = np.roll(bg, i * 3, axis=1) if pan else bg.copy()
        cv2.rectangle(f, (20 + i, 100), (50 + i, 160), (0, 0, 255), -1)          # a "person" walking
        w.write(f)
    w.release()


def test_triage_motion_and_roles():
    triage = _load("triage_videos")
    root = Path(tempfile.mkdtemp())
    _scene_video(root / "fixed.avi", pan=False)
    _scene_video(root / "pan.avi", pan=True)
    assert triage.is_static(triage.camera_motion(root / "fixed.avi")) is True
    assert triage.is_static(triage.camera_motion(root / "pan.avi")) is False
    R = lambda **k: {"opened": True, "h": 1080, "dur": 20.0, "static": True, "persons": 3.0, "hf": 0.2, "violations": 0, **k}
    rows = [R(), R(dur=25.0, persons=2.0, violations=5), R(dur=9.0), R(static=False), R(h=360), R(hf=0.7), {"opened": False}]
    for r in rows:
        r.setdefault("h", 0); r.setdefault("dur", 0.0); r.setdefault("static", None)
    c1 = triage.assign(rows)
    roles = [r["role"] for r in rows]
    assert c1 is rows[0] and roles[0] == "test" and rows[0]["name"] == "C1"          # most people, long, fixed
    assert roles[1] == "demo" and rows[1]["name"] == "D1"                            # fixed, has violations
    assert roles[2] == "test" and roles[3] == "train" and rows[3]["name"] == "A1"
    assert roles[4] == roles[5] == roles[6] == "" and "too small" in rows[4]["reason"] and "close-up" in rows[5]["reason"]
    assert rows[0]["keep_s"] == ""                                                    # 20 s < 30 s cap


def test_triage_to_prepare_clips_integration():
    triage, prepare_clips = _load("triage_videos"), _load("prepare_clips")
    from pipeline.detector import Dets
    root = Path(tempfile.mkdtemp())
    d = root / "downloads"
    d.mkdir()
    _scene_video(d / "a.avi"); _scene_video(d / "b.avi", pan=True)
    (d / "notes.txt").write_text("not a video")
    fake = lambda frame: Dets([[10, 10, 60, 150], [15, 10, 40, 40]], [0.9, 0.8], ["person", "no_helmet"])
    out = root / "draft.csv"
    triage.main(["--dir", str(d), "--out", str(out), "--site", "Pexels", "--licence", "Pexels licence"], detect_fn=fake)
    rows = list(csv.DictReader(open(out, newline="", encoding="utf-8")))
    assert len(rows) == 2 and {r["role"] for r in rows} <= {"test", "demo", "train", ""}
    assert all(r["site"] == "Pexels" for r in rows) and "bare heads" in rows[0]["note"] or "SKIP" in rows[0]["note"]
    prepare_clips.main(["--csv", str(out)], root=root)
    made = [p.stem for p in (root / "data" / "local" / "raw_clips").glob("*.mp4")]
    assert len(made) == len([r for r in rows if r["role"]])


def test_every_script_that_imports_pipeline_can_find_it():
    """Running 'python scripts/x.py' puts scripts/ (not the project root) on sys.path, so each script that imports
    the pipeline package must add the project root itself (this caught a real bug on the user's machine)."""
    import re
    bad = []
    for p in sorted((ROOT / "scripts").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        if re.search(r"^\s*(from|import) pipeline", src, re.M) and "sys.path.insert" not in src:
            bad.append(p.name)
    assert not bad, f"scripts that import pipeline without fixing sys.path: {bad}"


def test_triage_numbering_continues_after_existing_clips():
    triage = _load("triage_videos")
    R = lambda **k: {"opened": True, "h": 1080, "dur": 20.0, "static": False, "persons": 3.0, "hf": 0.2, "violations": 0, **k}
    rows = [R(), R()]
    triage.assign(rows, 480, {"A": 4, "C": 1})
    assert [r["name"] for r in rows] == ["A5", "A6"]
    rows = [R(static=True, persons=5.0)]
    c1 = triage.assign(rows, 480, {"C": 1})
    assert c1 is rows[0] and rows[0]["name"] == "C2"
    root = Path(tempfile.mkdtemp())
    (root / "data" / "local" / "raw_clips").mkdir(parents=True)
    for n in ("A1.mp4", "A3.mp4", "C2.mp4", "notes.mp4"):
        (root / "data" / "local" / "raw_clips" / n).write_bytes(b"x")
    assert dict(triage.existing_counts(root)) == {"A": 3, "C": 2}


def test_prepare_clips_refuses_to_reuse_a_name_for_a_different_video():
    prepare_clips = _load("prepare_clips")
    root = Path(tempfile.mkdtemp())
    _video(root / "one.avi", seconds=6); _video(root / "two.avi", seconds=6)
    hdr = ["src", "name", "role", "start", "duration", "frames", "url", "site", "licence", "author"]
    def write(rows):
        with open(root / "c.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    write([[str(root / "one.avi"), "A1", "train", "0", "", "3", "u", "s", "l", "a"]])
    prepare_clips.main(["--csv", str(root / "c.csv"), "--no-frames"], root=root)
    # same name, different video: must be reported as FAILED and must NOT overwrite or silently skip
    write([[str(root / "one.avi"), "A1", "train", "0", "", "3", "u", "s", "l", "a"],
           [str(root / "two.avi"), "A1", "train", "0", "", "3", "u", "s", "l", "a"]])
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepare_clips.main(["--csv", str(root / "c.csv"), "--no-frames"], root=root)
    out = buf.getvalue()
    assert "already used by 'one.avi'" in out and out.count("FAILED") >= 1
    assert len(list(csv.DictReader(open(root / "docs" / "footage_sources.csv")))) == 1


def test_prepare_clips_repairs_interrupted_work_but_protects_corrected_labels():
    prepare_clips = _load("prepare_clips")
    root = Path(tempfile.mkdtemp())
    _video(root / "v.avi", seconds=10)
    with open(root / "c.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src", "name", "role", "start", "duration", "frames", "url", "site", "licence", "author"])
        w.writerow([str(root / "v.avi"), "A1", "train", "0", "8", "6", "u", "s", "l", "a"])
        w.writerow([str(root / "v.avi"), "D1", "demo", "0", "8", "", "u", "s", "l", "a"])
    run = lambda: prepare_clips.main(["--csv", str(root / "c.csv")], root=root)
    run()
    local = root / "data" / "local"
    secs = lambda n: prepare_clips.clip_seconds(local / "raw_clips" / f"{n}.mp4")
    assert abs(secs("A1") - 8) < 0.2 and abs(secs("D1") - 8) < 0.2
    # 1) a truncated clip (e.g. a run that was interrupted) must be rebuilt, and the log must not get duplicates
    w = cv2.VideoWriter(str(local / "raw_clips" / "D1.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for _ in range(40):
        w.write(np.zeros((120, 160, 3), np.uint8))
    w.release()
    assert secs("D1") < 3
    run()
    assert abs(secs("D1") - 8) < 0.2
    assert [r["clip"] for r in csv.DictReader(open(root / "docs" / "footage_sources.csv"))].count("D1") == 1
    # 2) missing frames are restored while no corrected labels exist
    for p in list((local / "A1" / "images").glob("*.jpg"))[:3]:
        p.unlink()
    run()
    assert len(list((local / "A1" / "images").glob("*.jpg"))) == 6
    # 3) once corrected labels were imported (labels_prelabel exists) nothing is deleted or re-extracted
    (local / "A1" / "labels_prelabel").mkdir()
    keep = sorted((local / "A1" / "images").glob("*.jpg"))
    keep[0].unlink()
    (local / "A1" / "labels" / (keep[1].stem + ".txt")).write_text("0 0.5 0.5 0.2 0.2")
    run()
    assert len(list((local / "A1" / "images").glob("*.jpg"))) == 5
    assert (local / "A1" / "labels" / (keep[1].stem + ".txt")).read_text() == "0 0.5 0.5 0.2 0.2"


def test_zone_tool_skips_black_fade_in_frames():
    draw_zone = _load("draw_zone")
    root = Path(tempfile.mkdtemp())
    w = cv2.VideoWriter(str(root / "fade.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
    for i in range(80):
        w.write(np.zeros((120, 160, 3), np.uint8) if i < 30 else np.full((120, 160, 3), 110, np.uint8))
    w.release()
    frame, idx = draw_zone.pick_frame(root / "fade.avi", 0)
    assert 28 <= idx <= 32 and frame.mean() > 90                       # first bright frame (MJPG may shift by a frame)
    w = cv2.VideoWriter(str(root / "dark.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
    for _ in range(40):
        w.write(np.zeros((120, 160, 3), np.uint8))
    w.release()
    try:
        draw_zone.pick_frame(root / "dark.avi", 0)
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "black" in str(e)


def test_zone_tool_can_read_any_frame_for_the_slider():
    draw_zone = _load("draw_zone")
    root = Path(tempfile.mkdtemp())
    w = cv2.VideoWriter(str(root / "ramp.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
    for i in range(60):
        w.write(np.full((120, 160, 3), i * 4, np.uint8))
    w.release()
    cap = cv2.VideoCapture(str(root / "ramp.avi"))
    a, b = draw_zone.read_frame(cap, 10), draw_zone.read_frame(cap, 50)
    assert a is not None and b is not None and b.mean() > a.mean() + 100
    assert draw_zone.read_frame(cap, 5000) is None
    cap.release()


def test_zone_tool_keys_and_progress_bar():
    dz = _load("draw_zone")
    assert dz.seek_target(100, 13, 25, 1000) == 125 and dz.seek_target(100, ord("d"), 25, 1000) == 125   # Enter / D = +1 s
    assert dz.seek_target(100, 8, 25, 1000) == 75 and dz.seek_target(100, ord("a"), 25, 1000) == 75      # Backspace / A = -1 s
    assert dz.seek_target(10, 8, 25, 1000) == 0 and dz.seek_target(990, 13, 25, 1000) == 999             # clamped
    assert dz.seek_target(100, ord("s"), 25, 1000) is None and dz.seek_target(100, 255, 25, 1000) is None  # save / no key: no move
    assert dz.bar_to_frame(0, 1000, 500) == 0 and dz.bar_to_frame(1000, 1000, 500) == 499
    assert abs(dz.bar_to_frame(500, 1000, 501) - 250) <= 1
