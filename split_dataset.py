#!/usr/bin/env python3
"""Split one folder of grade images into data/train, data/val and data/test.

Input layout                          Output layout
    raw/BOP/*.jpg                         data/train/BOP/...   data/train/BOPF/...   data/train/OP/...
    raw/BOPF/*.jpg                        data/val/<grade>/...
    raw/OP/*.jpg                          data/test/<grade>/...

The split is stratified (each grade is split separately) and reproducible.
Use --max-side 512 to shrink large photos once, so every training epoch reads small
files instead of decoding 12-megapixel images again and again.

    python split_dataset.py raw --max-side 512
"""
import argparse
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from tea_grade.config import CLASSES_FILE, DATA_DIR
from tea_grade.dataio import IMG_EXTS, load_class_names


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="folder containing one sub-folder per grade")
    p.add_argument("--out", default=str(DATA_DIR))
    p.add_argument("--classes", default=str(CLASSES_FILE))
    p.add_argument("--val", type=float, default=0.15, help="validation fraction (default 0.15)")
    p.add_argument("--test", type=float, default=0.15, help="test fraction, 0 to skip (default 0.15)")
    p.add_argument("--max-side", type=int, default=0, help="shrink images so the longer side is at most this")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    args = p.parse_args()

    classes = load_class_names(args.classes)
    src, out = Path(args.source), Path(args.out)
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"'{out}' is not empty. Use --overwrite to replace it.")
        for split in ("train", "val", "test"):
            shutil.rmtree(out / split, ignore_errors=True)

    rng = random.Random(args.seed)
    print(f"{'grade':<8}{'train':>8}{'val':>8}{'test':>8}")
    for name in classes:
        folder = src / name
        if not folder.is_dir():
            raise SystemExit(f"Missing folder '{folder}' (classes.txt lists {name}).")
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS)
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
            for f in items:
                if args.max_side > 0:
                    with Image.open(f) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
                        im.save(dest / f"{f.stem}.jpg", quality=95)
                else:
                    shutil.copy2(f, dest / f.name)
        print(f"{name:<8}{len(parts['train']):>8}{len(parts['val']):>8}{len(parts['test']):>8}")
    print(f"\nDone. Dataset written to {out}")


if __name__ == "__main__":
    main()
