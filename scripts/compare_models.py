"""Merge eval_*.json and bench_*.json into one comparison table + accuracy/speed trade-off chart.
  python scripts/compare_models.py --split test_local
Outputs outputs/tables/comparison_<split>.csv and outputs/figures/tradeoff_<split>.png"""
import argparse, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test_all")
ap.add_argument("--precision", default="fp16")
a = ap.parse_args()
T = ROOT / "outputs" / "tables"
bench = {}
for p in T.glob("bench_*.json"):
    b = json.loads(p.read_text())
    if b["precision"] == a.precision:
        bench[b["name"]] = b
rows = []
for p in sorted(T.glob(f"eval_*_{a.split}.json")):
    e = json.loads(p.read_text())
    pc = e["per_class"]
    b = bench.get(e["name"], {})
    row = {"model": e["name"], "mAP50": e["map50"], "mAP50-95": e["map5095"]}
    for c in ("person", "helmet", "no_helmet", "vest", "no_vest"):
        row[f"recall_{c}"] = pc.get(c, {}).get("recall")
    row.update({"fps_model": b.get("fps_model"), "ms_inf": b.get("ms_inf"), "vram_mb": b.get("peak_vram_mb")})
    rows.append(row)
if not rows:
    raise SystemExit(f"no eval_*_{a.split}.json files in {T}; run scripts/evaluate.py first")
with open(T / f"comparison_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [r for r in rows if r["fps_model"] and r["mAP50-95"]]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for r in pts:
        ax.scatter(r["fps_model"], r["mAP50-95"], s=80)
        ax.annotate(r["model"], (r["fps_model"], r["mAP50-95"]), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("model FPS (batch 1, same GPU)"); ax.set_ylabel("mAP@0.5:0.95")
    ax.set_title(f"Accuracy vs speed ({a.split})"); ax.grid(alpha=.3)
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(ROOT / "outputs" / "figures" / f"tradeoff_{a.split}.png", dpi=160)
except Exception as e:
    print("[warn] chart skipped:", e)
