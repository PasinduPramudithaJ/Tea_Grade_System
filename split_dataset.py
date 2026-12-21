#!/usr/bin/env python3
"""Split one folder of grade images into data/train, data/val and data/test.

Images are copied exactly as they are: same bytes, same file names, same format and
size. Nothing is resized, converted or re-saved, every copy is compared byte for byte
with its original, and the source folder is never modified.

Input layout                          Output layout
    raw/BOP/*.jpg                         data/train/BOP/...   data/train/BOPF/...   data/train/OP/...
    raw/BOPF/*.jpg                        data/val/<grade>/...
    raw/OP/*.jpg                          data/test/<grade>/...

The split is stratified (each grade is split separately) and reproducible.

    python split_dataset.py raw
"""
import argparse
import filecmp
import random
import shutil
from pathlib import Path

from tea_grade.config import CLASSES_FILE, DATA_DIR
from tea_grade.dataio import IMG_EXTS, load_class_names


def _inside(a: Path, b: Path) -> bool:
    """True if a is b or lies somewhere inside b."""
    return a == b or b in a.parents


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="folder containing one sub-folder per grade")
    p.add_argument("--out", default=str(DATA_DIR))
    p.add_argument("--classes", default=str(CLASSES_FILE))
    p.add_argument("--val", type=float, default=0.15, help="validation fraction (default 0.15)")
    p.add_argument("--test", type=float, default=0.15, help="test fraction, 0 to skip (default 0.15)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true",
                   help="delete the train/val/test folders inside --out first (never touches the source)")
    args = p.parse_args()

    classes = load_class_names(args.classes)
    src, out = Path(args.source), Path(args.out)
    if not src.is_dir():
        raise SystemExit(f"Source folder '{src}' not found.")
    if _inside(src.resolve(), out.resolve()) or _inside(out.resolve(), src.resolve()):
        raise SystemExit("The source and output folders must be separate (neither inside the other).")
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"'{out}' is not empty. Use --overwrite to replace its train/val/test folders.")
        for split in ("train", "val", "test"):
            shutil.rmtree(out / split, ignore_errors=True)

    rng = random.Random(args.seed)
    renamed, skipped = [], []
    print(f"{'grade':<8}{'train':>8}{'val':>8}{'test':>8}")
    for name in classes:
        folder = src / name
        if not folder.is_dir():
            raise SystemExit(f"Missing folder '{folder}' (classes.txt lists {name}).")
        everything = sorted(f for f in folder.rglob("*") if f.is_file())
        files = [f for f in everything if f.suffix.lower() in IMG_EXTS]
        skipped += [f for f in everything if f.suffix.lower() not in IMG_EXTS]
        if len(files) < 3:
            raise SystemExit(f"'{folder}' has only {len(files)} images; need at least 3 per grade.")
        rng.shuffle(files)
        n_test = round(len(files) * args.test) if args.test > 0 else 0
        n_val = max(1, round(len(files) * args.val))
        parts = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, items in parts.items():
            dest = out / split / name
            if items:
                dest.mkdir(parents=True, exist_ok=True)
            used = set()
            for f in items:
                target_name = f.name
                if target_name.lower() in used:
                    # Two photos with the same file name end up in one folder: keep both and
                    # rename only the second (sub-folder name as prefix, or a number).
                    target_name = "_".join(f.relative_to(folder).parent.parts + (f.name,))
                    n = 1
                    while target_name.lower() in used:
                        n += 1
                        target_name = f"{f.stem}_{n}{f.suffix}"
                    renamed.append((f, target_name))
                used.add(target_name.lower())
                target = dest / target_name
                shutil.copy2(f, target)                      # exact copy, timestamps included
                if not filecmp.cmp(f, target, shallow=False):
                    raise SystemExit(f"Copy of '{f}' does not match the original. Stopping.")
        print(f"{name:<8}{len(parts['train']):>8}{len(parts['val']):>8}{len(parts['test']):>8}")

    if renamed:
        print(f"\n{len(renamed)} image(s) had the same file name as another image in the same folder; "
              f"both were kept and the second one was renamed:")
        for f, new in renamed[:10]:
            print(f"  {f} -> {new}")
    if skipped:
        print(f"\nNote: {len(skipped)} file(s) were not copied because they are not images "
              f"({', '.join(sorted({f.suffix.lower() or 'no extension' for f in skipped}))}).")
    print(f"\nDone. Images copied unchanged to {out}")


if __name__ == "__main__":
    main()