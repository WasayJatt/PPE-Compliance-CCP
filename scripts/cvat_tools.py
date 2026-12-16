"""Move frames + pre-labels into CVAT and bring the corrected labels back (CVAT format 'YOLO 1.1').

  1) python scripts/cvat_tools.py export --clips A1 A2 A3 --name task1
        -> outputs/cvat/task1/images.zip       (upload when creating the CVAT task)
        -> outputs/cvat/task1/annotations.zip  (CVAT: Actions > Upload annotations > YOLO 1.1)
  2) ... correct every box in CVAT, then Actions > Export task dataset > format 'YOLO 1.1' ...
  3) python scripts/cvat_tools.py import --zip C:/Users/you/Downloads/task1.zip --clips A1 A2 A3
        -> data/local/<clip>/labels/*.txt   (classes are matched BY NAME, so label order in CVAT does not matter;
           your original pre-labels are kept once in data/local/<clip>/labels_prelabel/)
"""
import argparse, shutil, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
IMG_EXT = {".jpg", ".jpeg", ".png"}


def clip_images(clips, root):
    items = []
    for c in clips:
        d = Path(root) / "data" / "local" / c / "images"
        found = sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT)
        if not found:
            sys.exit(f"no images in {d} (run extract_frames.py for clip '{c}' first)")
        items += [(c, p) for p in found]
    stems = Counter(p.stem for _, p in items)
    dup = [s for s, n in stems.items() if n > 1]
    if dup:
        sys.exit(f"duplicate image names across clips: {dup[:5]}")
    return items


def export(clips, name, root=ROOT):
    items = clip_images(clips, root)
    out = Path(root) / "outputs" / "cvat" / name
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:
        for _, p in items:
            z.write(p, p.name)
    with zipfile.ZipFile(out / "annotations.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "\n".join(CLASSES) + "\n")
        z.writestr("obj.data", f"classes = {len(CLASSES)}\ntrain = train.txt\nnames = obj.names\nbackup = backup/\n")
        z.writestr("train.txt", "\n".join(f"obj_train_data/{p.name}" for _, p in items) + "\n")
        for c, p in items:
            lp = Path(root) / "data" / "local" / c / "labels" / f"{p.stem}.txt"
            z.writestr(f"obj_train_data/{p.stem}.txt", lp.read_text(encoding="utf-8") if lp.exists() else "")
    print(f"{len(items)} images from {len(clips)} clip(s) -> {out}")
    return out


def _names_from_zip(z):
    for n in z.namelist():
        if Path(n).name == "obj.names":
            return [l.strip() for l in z.read(n).decode("utf-8").splitlines() if l.strip()]
    for n in z.namelist():
        if Path(n).name in ("data.yaml", "dataset.yaml"):
            import yaml
            names = yaml.safe_load(z.read(n).decode("utf-8")).get("names")
            return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    return None


def import_zip(zip_path, clips, root=ROOT, empty_ok=False):
    index = {p.stem: (c, p) for c, p in clip_images(clips, root)}
    with zipfile.ZipFile(zip_path) as z:
        names = _names_from_zip(z)
        if names is None:
            print("[warn] no obj.names / data.yaml in the zip: assuming the class order person, helmet, no_helmet, vest, no_vest")
            names = CLASSES
        lower = [n.strip().lower() for n in names]
        unknown = [n for n in lower if n not in CLASSES]
        if unknown:
            sys.exit(f"CVAT label names {unknown} are not among {CLASSES}. Rename the labels in CVAT (Task > Constructor).")
        remap = {i: CLASSES.index(n) for i, n in enumerate(lower)}
        files = {}
        for n in z.namelist():
            p = Path(n)
            if p.suffix == ".txt" and p.stem in index and p.name not in ("train.txt", "valid.txt"):
                files[p.stem] = n
        missing = [s for s in index if s not in files]
        if missing and not empty_ok:
            sys.exit(f"{len(missing)} of {len(index)} frames have no label file in this export (e.g. {missing[:3]}).\n"
                     "Wrong zip / wrong clips list? If those frames really contain NO objects, re-run with --empty-ok.")
        counts = defaultdict(Counter)
        for stem, (clip, img) in index.items():
            lab_dir = Path(root) / "data" / "local" / clip / "labels"
            pre = Path(root) / "data" / "local" / clip / "labels_prelabel"
            if lab_dir.exists() and not pre.exists():
                shutil.copytree(lab_dir, pre)
            lab_dir.mkdir(parents=True, exist_ok=True)
            lines = []
            if stem in files:
                for line in z.read(files[stem]).decode("utf-8").splitlines():
                    v = line.split()
                    if len(v) < 5:
                        continue
                    cid = int(float(v[0]))
                    if cid not in remap:
                        sys.exit(f"{files[stem]}: class id {cid} is not in obj.names")
                    lines.append(f"{remap[cid]} " + " ".join(f"{float(x):.6f}" for x in v[1:5]))
                    counts[clip][CLASSES[remap[cid]]] += 1
            (lab_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"imported labels for {len(index)} frames ({len(missing)} had no file -> written as empty)")
    print(f"{'clip':<10}" + "".join(f"{c:>11}" for c in CLASSES))
    for clip in clips:
        print(f"{clip:<10}" + "".join(f"{counts[clip][c]:>11}" for c in CLASSES))
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--clips", nargs="+", required=True); e.add_argument("--name", required=True)
    i = sub.add_parser("import"); i.add_argument("--zip", required=True); i.add_argument("--clips", nargs="+", required=True)
    i.add_argument("--empty-ok", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(a.clips, a.name)
    else:
        import_zip(a.zip, a.clips, empty_ok=a.empty_ok)


if __name__ == "__main__":
    main()
