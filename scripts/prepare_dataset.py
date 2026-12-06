"""Build the unified 5-class dataset from configs/sources.yaml + your local frames.

  python scripts/prepare_dataset.py

What it does (each step is a design decision to cite in the technical note):
  1. remap every source's classes to person/helmet/no_helmet/vest/no_vest (unmapped classes dropped)
  2. perceptual-hash dedupe (test -> val -> train priority) so no image leaks between splits
  3. local clips split BY CLIP (train/val/test lists in the config), never by random frame
  4. class-balance report (CSV + PNG) and repeat-factor oversampling of rare-class images
  5. writes data/processed/{train,val_public,val_local,test_public,test_local}, list files, ppe.yaml / ppe_plain.yaml
"""
import argparse, csv, math, random, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}


def dhash(path, size=16):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten()).tobytes().hex()


def find_images(src_root, split):
    for d in SPLIT_DIRS[split]:
        for cand in (src_root / d / "images", src_root / "images" / d):
            if cand.is_dir():
                return sorted(p for p in cand.iterdir() if p.suffix.lower() in IMG_EXT)
    return []


def read_label_rows(lp):
    rows = []
    if lp.exists():
        for line in lp.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) >= 5:
                rows.append((int(float(v[0])), list(map(float, v[1:]))))
    return rows


def to_xywh(nums):
    if len(nums) == 4:
        cx, cy, w, h = nums
    else:  # polygon -> bbox
        xs, ys = nums[0::2], nums[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    x1, y1, x2, y2 = max(0, cx - w / 2), max(0, cy - h / 2), min(1, cx + w / 2), min(1, cy + h / 2)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def load_source(src, target_idx):
    root = ROOT / src["path"]
    if not (root / "data.yaml").exists():
        sys.exit(f"[error] {root / 'data.yaml'} not found. Download source '{src['name']}' in YOLO format into "
                 f"{root} first (see configs/sources.yaml), or remove it from the config.")
    meta = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = meta["names"]
    names = {i: n for i, n in enumerate(names)} if isinstance(names, list) else {int(k): v for k, v in names.items()}
    cmap = {str(k).strip().lower(): v for k, v in src["class_map"].items()}
    id2t = {}
    for i, n in names.items():
        t = cmap.get(str(n).strip().lower())
        if t is not None:
            id2t[i] = target_idx[t]
    unmapped = [n for n in names.values() if str(n).strip().lower() not in cmap]
    if unmapped:
        print(f"  [warn] {src['name']}: source classes not in class_map (dropped): {unmapped}")
    return root, id2t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sources.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    classes = cfg["target_classes"]
    tidx = {c: i for i, c in enumerate(classes)}
    bal = cfg.get("balance", {})
    rng = random.Random(a.seed)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)

    # ---------------- gather public records (test -> val -> train for dedupe priority) ----------------
    records = {"test_public": [], "val_public": [], "train": []}
    seen = {}
    for split, key in (("test", "test_public"), ("val", "val_public"), ("train", "train")):
        for src in cfg.get("sources") or []:
            root, id2t = load_source(src, tidx)
            imgs = find_images(root, split)
            if split == "val" and not imgs:
                continue  # handled below (carve from train)
            kept = dup = 0
            for im in imgs:
                rows = []
                for c, nums in read_label_rows(_label_for(im)):
                    if c in id2t:
                        rows.append((id2t[c], to_xywh(nums)))
                if not rows:
                    continue
                if bal.get("dedupe", True):
                    try:
                        h = dhash(im)
                    except Exception:
                        continue
                    if h in seen:
                        dup += 1; continue
                    seen[h] = split
                records[key].append({"img": im, "rows": rows, "name": f"{src['name']}_{im.stem}", "local": False})
                kept += 1
            print(f"  {src['name']:<12} {split:<5} kept={kept:<6} duplicates_removed={dup}")
    if not records["val_public"] and records["train"]:          # no val split anywhere: carve 10% of train
        rng.shuffle(records["train"])
        k = max(1, len(records["train"]) // 10)
        records["val_public"], records["train"] = records["train"][:k], records["train"][k:]
        print(f"  [info] no public val split found: carved {k} images from train")

    # ---------------- local clips (split by clip) ----------------
    loc = cfg.get("local") or {}
    local_map = {"train": "train", "val": "val_local", "test": "test_local"}
    for split, key in local_map.items():
        for clip in loc.get(split) or []:
            croot = ROOT / "data" / "local" / clip
            imgs = sorted(p for p in (croot / "images").glob("*") if p.suffix.lower() in IMG_EXT)
            if not imgs:
                print(f"  [warn] local clip '{clip}' has no images in {croot / 'images'}")
            for im in imgs:
                rows = []
                for c, nums in read_label_rows(croot / "labels" / (im.stem + ".txt")):
                    if 0 <= c < len(classes):
                        rows.append((c, to_xywh(nums)))
                records.setdefault(key, []).append({"img": im, "rows": rows, "name": f"local_{clip}_{im.stem}",
                                                    "local": True})
    for k in ("val_local", "test_local"):
        records.setdefault(k, [])

    # ---------------- write split folders ----------------
    final = {}
    for key, recs in records.items():
        (out / key / "images").mkdir(parents=True, exist_ok=True)
        (out / key / "labels").mkdir(parents=True, exist_ok=True)
        final[key] = []
        for r in recs:
            ip = out / key / "images" / (r["name"] + r["img"].suffix.lower())
            shutil.copy2(r["img"], ip)
            (out / key / "labels" / (r["name"] + ".txt")).write_text(
                "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, (x, y, w, h) in r["rows"]), encoding="utf-8")
            final[key].append({"path": ip, "classes": {c for c, _ in r["rows"]}, "local": r["local"],
                               "counts": Counter(c for c, _ in r["rows"])})

    # ---------------- repeat-factor oversampling for train ----------------
    train = final["train"]
    n = max(len(train), 1)
    freq = {c: sum(1 for r in train if c in r["classes"]) / n for c in range(len(classes))}
    t, cap = bal.get("rfs_threshold", 0.3), bal.get("max_repeat", 4)
    r_cls = {c: (min(cap, max(1.0, math.sqrt(t / f))) if f > 0 else 1.0) for c, f in freq.items()}
    local_rep = int(loc.get("repeat", 1))
    train_plain, train_bal = [], []
    for r in train:
        rep = max([r_cls[c] for c in r["classes"]] + [1.0])
        rep = max(1, int(round(rep)))
        if r["local"]:
            rep = max(rep, local_rep)
        train_plain.append(r["path"])
        train_bal.extend([r["path"]] * rep)
        r["rep"] = rep

    lists = out / "lists"
    lists.mkdir(parents=True, exist_ok=True)

    def write_list(name, paths):
        (lists / name).write_text("\n".join(p.resolve().as_posix() for p in paths) + "\n", encoding="utf-8")

    write_list("train_plain.txt", train_plain)
    write_list("train_balanced.txt", train_bal)
    write_list("val.txt", [r["path"] for k in ("val_public", "val_local") for r in final[k]])
    write_list("test_public.txt", [r["path"] for r in final["test_public"]])
    write_list("test_local.txt", [r["path"] for r in final["test_local"]])
    write_list("test_all.txt", [r["path"] for k in ("test_public", "test_local") for r in final[k]])

    for fname, tr in (("ppe.yaml", "train_balanced.txt"), ("ppe_plain.yaml", "train_plain.txt")):
        y = {"path": out.resolve().as_posix(), "train": (lists / tr).resolve().as_posix(),
             "val": (lists / "val.txt").resolve().as_posix(), "test": (lists / "test_all.txt").resolve().as_posix(),
             "names": {i: c for i, c in enumerate(classes)}}
        (out / fname).write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf-8")

    # ---------------- class balance report ----------------
    rows_csv = []
    inst = {}
    for key, recs in final.items():
        cnt, img_cnt = Counter(), Counter()
        for r in recs:
            cnt.update(r["counts"]); img_cnt.update(r["classes"])
        inst[key] = cnt
        for c in range(len(classes)):
            rows_csv.append([key, classes[c], img_cnt[c], cnt[c]])
    eff = Counter()
    for r in train:
        for c, k in r["counts"].items():
            eff[c] += k * r["rep"]
    for c in range(len(classes)):
        rows_csv.append(["train_balanced_effective", classes[c], "", eff[c]])
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "outputs" / "tables" / "class_balance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "class", "images", "instances"]); w.writerows(rows_csv)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        groups = [("train (plain)", inst["train"]), ("train (balanced)", eff), ("val_public", inst["val_public"]),
                  ("val_local", inst["val_local"]), ("test_public", inst["test_public"]), ("test_local", inst["test_local"])]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        wdt = 0.8 / len(groups)
        for gi, (lab, cnt) in enumerate(groups):
            ax.bar(np.arange(len(classes)) + gi * wdt, [cnt[c] for c in range(len(classes))], wdt, label=lab)
        ax.set_xticks(np.arange(len(classes)) + 0.4 - wdt / 2); ax.set_xticklabels(classes)
        ax.set_ylabel("instances"); ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title("Class balance")
        (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
        fig.tight_layout(); fig.savefig(ROOT / "outputs" / "figures" / "class_balance.png", dpi=150)
    except Exception as e:
        print("[warn] could not plot class balance:", e)

    print("\n=== class balance (instances) ===")
    print(f"{'split':<26}" + "".join(f"{c:>11}" for c in classes))
    for lab, cnt in [("train (plain)", inst["train"]), ("train (balanced eff.)", eff)] + \
            [(k, inst[k]) for k in ("val_public", "val_local", "test_public", "test_local")]:
        print(f"{lab:<26}" + "".join(f"{cnt[c]:>11}" for c in range(len(classes))))
    print(f"\nimages: train={len(train)} (list has {len(train_bal)} with repeats), " +
          ", ".join(f"{k}={len(final[k])}" for k in ("val_public", "val_local", "test_public", "test_local")))
    print("repeat factors per class:", {classes[c]: round(v, 2) for c, v in r_cls.items()})
    low = [classes[c] for c in range(len(classes)) if inst["train"][c] < 300]
    if low:
        print(f"[warn] classes with <300 train instances: {low} (more data or stronger augmentation needed)")
    if not final["test_local"]:
        print("[warn] no local TEST frames: add a local test clip in configs/sources.yaml (local.test)")
    print(f"\nwrote {out}  ->  train with: --data {out / 'ppe.yaml'}")


def _label_for(img):
    s = str(img).replace("\\", "/")
    i = s.rfind("/images/")
    return Path(s[:i] + "/labels/" + s[i + 8:]).with_suffix(".txt")


if __name__ == "__main__":
    main()
