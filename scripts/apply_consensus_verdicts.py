"""Apply Wasay's verdicts from outputs/consensus/verdicts.csv. NON-DESTRUCTIVE.

  python scripts/apply_consensus_verdicts.py            # dry run: just shows what would happen
  python scripts/apply_consensus_verdicts.py --write    # writes outputs/consensus/labels_final/<clip>/<frame>.txt

verdict values (case-insensitive):
  ok / approve   -> use the consensus labels (outputs/consensus/labels/<clip>/<frame>.txt)
  keep           -> keep the existing labels (data/local/<clip>/labels/<frame>.txt) unchanged
  fix            -> frame needs manual correction; it is listed and NOT written
  skip           -> frame is left out of labels_final
  (blank)        -> treated as 'not reviewed yet'; listed, not written
Nothing under data/ is modified. After reviewing, copy labels_final into data/local yourself if you accept them.
"""
import argparse, csv, shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "consensus"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default=str(OUT / "verdicts.csv"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.verdicts, encoding="utf-8-sig")))
    cnt = Counter()
    todo = []
    for r in rows:
        v = (r.get("verdict") or "").strip().lower()
        clip, frame = r["clip"], r["frame"]
        if v in ("ok", "approve", "approved", "yes", "y"):
            src = OUT / "labels" / clip / f"{frame}.txt"; cnt["ok"] += 1
        elif v in ("keep", "existing"):
            src = ROOT / "data/local" / clip / "labels" / f"{frame}.txt"; cnt["keep"] += 1
        elif v in ("fix", "skip"):
            cnt[v] += 1; todo.append((clip, frame, v)); continue
        else:
            cnt["unreviewed"] += 1; todo.append((clip, frame, "unreviewed")); continue
        if a.write:
            dst = OUT / "labels_final" / clip / f"{frame}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.exists():
                shutil.copyfile(src, dst)
            else:
                dst.write_text("", encoding="utf-8")
    print(dict(cnt))
    if todo:
        print("still needs attention:")
        for t in todo[:200]:
            print("  ", *t)
    print("written to", OUT / "labels_final" if a.write else "(dry run - add --write to write labels_final)")


if __name__ == "__main__":
    main()
