"""Triage evaluation errors in minutes: contact sheets -> one typed string per sheet -> summary.

  1) python scripts/review_errors.py build --errors outputs/tables/errors_rtdetr_l_val_ultra.csv --name rtdetr_l_val_ultra --classes no_helmet no_vest person
  2) python scripts/review_errors.py label --name rtdetr_l_val_ultra
  3) python scripts/review_errors.py summarize --name rtdetr_l_val_ultra --eval outputs/tables/eval_rtdetr_l_val_ultra.json

Tiles: RED box = FN (labeled object the model missed), BLUE box = FP (model detection with no matching label).
Verdict per tile (one letter):
  m  real model error (label is fine; the model missed it / invented it / merged two people)
  l  missing label (the detection is correct: a real object of that class that nobody labeled)
  w  wrong or doubtful label (the labeled object is not clearly that class, or too small/hidden to call)
  d  duplicate / double detection of an object that was already detected
  u  can't tell        .  skip this tile
Everything runs on the CPU and reads only the saved error CSV and images (safe while training runs).
This is a DIAGNOSTIC: do not edit test labels based on what the model got wrong (it would flatter the results).
"""
import argparse, ast, csv, os, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
VERDICTS = {"m": "model error", "l": "missing label", "w": "wrong/doubtful label", "d": "duplicate", "u": "unclear"}
TILE, COLS, ROWS = 320, 4, 3
PER_SHEET = COLS * ROWS
FIELDS = ["id", "sheet", "kind", "class", "image", "box", "conf", "cause_auto", "group_total", "verdict"]


def rdir(name, root=ROOT):
    return Path(root) / "outputs" / "review" / name


def render_tile(item, size=TILE):
    canvas = np.full((size, size, 3), 40, np.uint8)
    im = cv2.imread(item["image"])
    box = item["box"] if isinstance(item["box"], list) else ast.literal_eval(item["box"])
    if im is not None:
        H, W = im.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        pad = int(max(40, 0.6 * max(x2 - x1, y2 - y1)))
        cx1, cy1, cx2, cy2 = max(0, int(x1 - pad)), max(0, int(y1 - pad)), min(W, int(x2 + pad)), min(H, int(y2 + pad))
        crop = im[cy1:cy2, cx1:cx2].copy()
        if crop.size:
            col = (0, 0, 255) if item["kind"] == "FN" else (255, 0, 0)
            cv2.rectangle(crop, (int(x1 - cx1), int(y1 - cy1)), (int(x2 - cx1), int(y2 - cy1)), col, 2)
            h, w = crop.shape[:2]
            s = size / max(h, w)
            crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))),
                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
            h, w = crop.shape[:2]
            oy, ox = (size - h) // 2, (size - w) // 2
            canvas[oy:oy + h, ox:ox + w] = crop
    else:
        cv2.putText(canvas, "image not found", (10, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    head = f"{item['id']}  {item['kind']} {item['class']}"
    cv2.rectangle(canvas, (0, 0), (size, 30), (0, 0, 0), -1)
    cv2.putText(canvas, head, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if str(item.get("conf", "")) not in ("", "None"):
        cv2.putText(canvas, f"conf {item['conf']}", (6, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (size - 1, size - 1), (255, 255, 255), 1)
    return canvas


def make_sheet(items):
    tiles = [render_tile(it) for it in items] + [np.full((TILE, TILE, 3), 20, np.uint8)] * (PER_SHEET - len(items))
    rows = [np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
    return np.vstack(rows)


def read_review(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_review(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def cmd_build(a, root=ROOT):
    out = rdir(a.name, root)
    if (out / "review.csv").exists() and not a.force:
        sys.exit(f"{out / 'review.csv'} already exists (it holds your verdicts). Use --force to rebuild.")
    rows = list(csv.DictReader(open(a.errors, newline="", encoding="utf-8")))
    rows = [r for r in rows if (not a.classes or r["class"] in a.classes) and (not a.kinds or r["kind"] in a.kinds)]
    if not rows:
        sys.exit("no error rows match the filters")
    rng = random.Random(a.seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["class"], r["kind"])].append(r)
    items = []
    for key in sorted(groups):
        g = groups[key]
        rng.shuffle(g)
        for r in g[:a.max_per_group]:
            items.append({**{k: r.get(k, "") for k in ("kind", "class", "image", "box", "conf", "cause_auto")},
                          "group_total": len(g), "verdict": ""})
    for i, it in enumerate(items, 1):
        it["id"], it["sheet"] = i, (i - 1) // PER_SHEET + 1
    out.mkdir(parents=True, exist_ok=True)
    n_sheets = (len(items) + PER_SHEET - 1) // PER_SHEET
    for s in range(1, n_sheets + 1):
        cv2.imwrite(str(out / f"sheet_{s:02d}.png"), make_sheet([it for it in items if it["sheet"] == s]))
    write_review(out / "review.csv", items)
    print(f"{len(items)} tiles on {n_sheets} sheets -> {out}")
    for key in sorted(groups):
        print(f"  {key[1]} {key[0]:<10} total {len(groups[key]):>4}  sampled {min(len(groups[key]), a.max_per_group)}")
    print("next: python scripts\\review_errors.py label --name", a.name)


def cmd_label(a, root=ROOT):
    out = rdir(a.name, root)
    rows = read_review(out / "review.csv")
    n_sheets = max(int(r["sheet"]) for r in rows)
    print("verdicts: m=model error  l=missing label  w=wrong/doubtful label  d=duplicate  u=unclear  .=skip")
    print("type one letter per tile in reading order (left->right, top->bottom); 's' = skip sheet, 'q' = save and quit\n")
    for s in range(1, n_sheets + 1):
        sheet_rows = [r for r in rows if int(r["sheet"]) == s]
        if all(r["verdict"] for r in sheet_rows) and not a.redo:
            continue
        path = out / f"sheet_{s:02d}.png"
        if not a.no_open:
            try:
                os.startfile(str(path))  # Windows: opens in the default image viewer
            except Exception:
                print("open this file yourself:", path)
        while True:
            ids = f"{sheet_rows[0]['id']}-{sheet_rows[-1]['id']}"
            ans = input(f"sheet {s}/{n_sheets} (ids {ids}, {len(sheet_rows)} tiles) > ").strip().lower().replace(" ", "")
            if ans == "q":
                write_review(out / "review.csv", rows)
                print("saved.")
                return
            if ans == "s":
                break
            if len(ans) != len(sheet_rows) or any(ch not in "mlwdu." for ch in ans):
                print(f"  need exactly {len(sheet_rows)} characters from m l w d u . (got {len(ans)}), try again")
                continue
            for r, ch in zip(sheet_rows, ans):
                if ch != ".":
                    r["verdict"] = ch
            break
        write_review(out / "review.csv", rows)
    write_review(out / "review.csv", rows)
    print("all sheets done. next: python scripts\\review_errors.py summarize --name", a.name)


def cmd_summarize(a, root=ROOT):
    out = rdir(a.name, root)
    rows = read_review(out / "review.csv")
    lab = [r for r in rows if r["verdict"]]
    if not lab:
        sys.exit("no verdicts yet - run the label step first")
    by = defaultdict(list)
    for r in lab:
        by[(r["class"], r["kind"])].append(r)
    codes = list(VERDICTS)
    print(f"\n{len(lab)} of {len(rows)} tiles labeled")
    print(f"{'class':<11}{'kind':<5}{'total':>6}{'n':>5}" + "".join(f"{VERDICTS[c][:11]:>13}" for c in codes))
    summary = []
    for key in sorted(by):
        g = by[key]
        cnt = Counter(r["verdict"] for r in g)
        total = int(g[0]["group_total"])
        print(f"{key[0]:<11}{key[1]:<5}{total:>6}{len(g):>5}" + "".join(f"{cnt[c] / len(g):>13.0%}" for c in codes))
        summary.append({"class": key[0], "kind": key[1], "group_total": total, "n_labeled": len(g),
                        **{f"frac_{c}": round(cnt[c] / len(g), 3) for c in codes}})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    if a.eval:
        import json
        per = json.loads(Path(a.eval).read_text(encoding="utf-8"))["per_class"]
        print("\nLABEL-CORRECTED ESTIMATE (diagnostic only - not a reportable result; sample-based, so approximate)")
        print(f"{'class':<11}{'recall':>8}{'->':>4}{'est.':>7}{'prec':>8}{'->':>4}{'est.':>7}")
        for cls, p in per.items():
            fpl = fnw = 0.0
            if (cls, "FP") in by:
                g = by[(cls, "FP")]
                fpl = p["fp"] * sum(r["verdict"] == "l" for r in g) / len(g)
            if (cls, "FN") in by:
                g = by[(cls, "FN")]
                fnw = p["fn"] * sum(r["verdict"] == "w" for r in g) / len(g)
            tp = p["tp"] + fpl
            gt = p["gt"] + fpl - fnw
            fp = p["fp"] - fpl
            r0 = p["tp"] / p["gt"] if p["gt"] else float("nan")
            p0 = p["tp"] / (p["tp"] + p["fp"]) if (p["tp"] + p["fp"]) else float("nan")
            print(f"{cls:<11}{r0:>8.3f}{'->':>4}{(tp / gt if gt else float('nan')):>7.3f}"
                  f"{p0:>8.3f}{'->':>4}{(tp / (tp + fp) if (tp + fp) else float('nan')):>7.3f}")
    n = 0
    for r in lab:
        if r["verdict"] == "m":
            d = out / "curated" / (r["cause_auto"] or "other")
            d.mkdir(parents=True, exist_ok=True)
            item = {**r, "box": ast.literal_eval(r["box"])}
            cv2.imwrite(str(d / f"{int(r['id']):03d}_{r['kind']}_{r['class']}.png"), render_tile(item, 480))
            n += 1
    print(f"\nwrote {out / 'summary.csv'} and {n} real-model-error tiles to {out / 'curated'} (use these in the error analysis)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--errors", required=True, help="outputs/tables/errors_<model>_<split>.csv from evaluate.py --dump-errors")
    b.add_argument("--name", required=True)
    b.add_argument("--classes", nargs="*", default=None)
    b.add_argument("--kinds", nargs="*", default=None, choices=["FN", "FP"])
    b.add_argument("--max-per-group", type=int, default=36)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--force", action="store_true")
    l = sub.add_parser("label")
    l.add_argument("--name", required=True)
    l.add_argument("--redo", action="store_true")
    l.add_argument("--no-open", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--name", required=True)
    s.add_argument("--eval", default=None, help="outputs/tables/eval_<model>_<split>.json for the corrected estimate")
    a = ap.parse_args(argv)
    {"build": cmd_build, "label": cmd_label, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
