"""Score the alert logic against events YOU wrote down while watching the clip.

  python scripts/eval_alerts.py --alerts outputs/alerts/D1.jsonl --events data/local/D1_events.csv --name D1

events.csv (one row per violation you can SEE inside the zone; times in seconds of the clip):
  type,start_s,end_s,note
  no_helmet,12.0,21.5,worker in grey shirt crosses the zone
  no_helmet,40.0,41.5,short crossing - must NOT alert
An event lasting >= min-duration (3 s) is EXPECTED to raise exactly one alert, between start+3s-tol and end+tol.
Shorter events must raise none. Reports recall, precision, duplicate alerts, false alerts and alert delay.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]


def score(alerts, events, min_duration=3.0, tol=1.0):
    exp = [e for e in events if e["end_s"] - e["start_s"] >= min_duration]
    short = [e for e in events if e["end_s"] - e["start_s"] < min_duration]
    win = [(e["start_s"] + min_duration - tol, e["end_s"] + tol) for e in exp]
    A, E = len(alerts), len(exp)
    cost = np.full((max(A, 1), max(E, 1)), 1e6)
    for i, al in enumerate(alerts):
        for j, e in enumerate(exp):
            if al["type"] == e["type"] and win[j][0] <= al["time_s"] <= win[j][1]:
                cost[i, j] = abs(al["time_s"] - (e["start_s"] + min_duration))
    matched, delays = {}, []
    if A and E:
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e5:
                matched[i] = j
                delays.append(alerts[i]["time_s"] - (exp[j]["start_s"] + min_duration))
    dup = false = 0
    for i, al in enumerate(alerts):
        if i in matched:
            continue
        if any(al["type"] == e["type"] and w[0] <= al["time_s"] <= w[1] for e, w in zip(exp, win)):
            dup += 1
        else:
            false += 1
    suppressed = sum(1 for e in short if not any(
        al["type"] == e["type"] and e["start_s"] <= al["time_s"] <= e["end_s"] + tol + min_duration for al in alerts))
    detected = len(set(matched.values()))
    return {"expected_events": E, "detected": detected, "missed": E - detected,
            "recall": detected / E if E else None, "alerts": A, "true_alerts": len(matched), "duplicate_alerts": dup,
            "false_alerts": false, "precision": len(matched) / A if A else None,
            "short_events": len(short), "short_events_correctly_silent": suppressed,
            "mean_delay_s": float(np.mean(delays)) if delays else None, "max_delay_s": float(np.max(delays)) if delays else None}


def load_alerts(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_events(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    return [{"type": r["type"].strip(), "start_s": float(r["start_s"]), "end_s": float(r["end_s"]),
             "note": r.get("note", "")} for r in rows if r.get("type")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--name", default="alerts")
    ap.add_argument("--min-duration", type=float, default=3.0)
    ap.add_argument("--tol", type=float, default=1.0)
    a = ap.parse_args(argv)
    res = score(load_alerts(a.alerts), load_events(a.events), a.min_duration, a.tol)
    out = ROOT / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"alerts_{a.name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(f"{k:<30}{'-' if v is None else (round(v, 3) if isinstance(v, float) else v)}")
    if res["duplicate_alerts"] or res["false_alerts"] or res["missed"]:
        print("\nlook at the alert times vs your events: a missed event means the detector/association did not see the "
              "violation for 3 s in a row; a false alert is usually a wrong class or a track that split in two.")


if __name__ == "__main__":
    main()
