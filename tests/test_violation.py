from pipeline.violation import ViolationEngine, EngineConfig

POLY = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]
FPS = 25.0


def person(tid, x=500, y2=800, helmet="no_helmet", hc=0.7, vest="vest", vc=0.8):
    return {"track_id": tid, "bbox": [x - 40, y2 - 200, x + 40, y2],
            "helmet_state": helmet, "helmet_conf": hc, "vest_state": vest, "vest_conf": vc}


def run(engine, frames, start=0):
    alerts = []
    for i, people in enumerate(frames):
        alerts += engine.update((start + i) / FPS, people)
    return alerts


def test_one_alert_after_threshold_not_per_frame():
    e = ViolationEngine(POLY)
    a = run(e, [[person(1)] for _ in range(int(6 * FPS))])
    assert len(a) == 1 and a[0]["type"] == "no_helmet"
    assert 2.9 <= a[0]["duration_s"] <= 3.2


def test_short_violation_no_alert():
    e = ViolationEngine(POLY)
    frames = [[person(1)] for _ in range(int(1.5 * FPS))] + [[person(1, helmet="helmet")] for _ in range(int(3 * FPS))]
    assert run(e, frames) == []


def test_outside_zone_no_alert():
    e = ViolationEngine([(0, 0), (100, 0), (100, 100), (0, 100)])
    assert run(e, [[person(1)] for _ in range(int(6 * FPS))]) == []


def test_flicker_with_unknown_frames_still_alerts_once():
    e = ViolationEngine(POLY)
    frames = []
    for i in range(int(7 * FPS)):
        if i % 5 == 0:
            frames.append([person(1, helmet="unknown", hc=0.0)])
        else:
            frames.append([person(1)])
    a = run(e, frames)
    assert len(a) == 1


def test_single_false_compliant_frame_does_not_break_timer():
    e = ViolationEngine(POLY)
    frames = [[person(1)] for _ in range(int(2 * FPS))] + [[person(1, helmet="helmet", hc=0.4)]] + \
             [[person(1)] for _ in range(int(3 * FPS))]
    assert len(run(e, frames)) == 1


def test_id_switch_does_not_duplicate_alert():
    e = ViolationEngine(POLY)
    f1 = [[person(1)] for _ in range(int(4.5 * FPS))]            # alerts at ~3 s
    f2 = [[person(2, x=520)] for _ in range(int(5 * FPS))]       # same spot, new id right after
    a = run(e, f1 + f2)
    assert len(a) == 1 and a[0]["track_id"] == 1
    assert len(e.suppressed) >= 1


def test_two_adjacent_workers_both_alert():
    e = ViolationEngine(POLY)
    a = run(e, [[person(1, x=400), person(2, x=480)] for _ in range(int(5 * FPS))])
    assert sorted(x["track_id"] for x in a) == [1, 2]


def test_rearm_after_compliance():
    e = ViolationEngine(POLY)
    frames = [[person(1)] for _ in range(int(4 * FPS))] + \
             [[person(1, helmet="helmet")] for _ in range(int(7 * FPS))] + \
             [[person(1)] for _ in range(int(4.5 * FPS))]
    a = run(e, frames)
    assert len(a) == 2


def test_no_vest_is_independent_of_helmet():
    e = ViolationEngine(POLY)
    a = run(e, [[person(1, helmet="helmet", vest="no_vest", vc=0.8)] for _ in range(int(5 * FPS))])
    assert [x["type"] for x in a] == ["no_vest"]


def test_reappearing_track_does_not_instantly_alert():
    e = ViolationEngine(POLY)
    seen = [[person(1)] for _ in range(int(1 * FPS))]
    gone = [[] for _ in range(int(2 * FPS))]
    back = [[person(1)] for _ in range(int(1 * FPS))]
    assert run(e, seen + gone + back) == []
