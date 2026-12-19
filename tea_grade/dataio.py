"""Datasets, transforms and data loaders."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def load_class_names(path) -> list[str]:
    """classes.txt is the single source of truth for class order."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    names = [ln.strip() for ln in lines if ln.strip()]
    if len(names) < 2:
        raise ValueError(f"{path} needs at least two classes, found {len(names)}.")
    if len(set(names)) != len(names):
        raise ValueError(f"{path} contains duplicate class names.")
    return names


class OrderedImageFolder(datasets.ImageFolder):
    """ImageFolder whose label indices follow classes.txt instead of alphabetical order.

    The original script read names from classes.txt but let ImageFolder pick the
    indices, so the two could silently disagree. Here the folder names must match
    classes.txt exactly and the index of each class is its line number.
    """

    def __init__(self, root, class_names, **kwargs):
        self._wanted = list(class_names)
        super().__init__(root, **kwargs)

    def find_classes(self, directory):
        found = sorted(e.name for e in os.scandir(directory) if e.is_dir())
        missing = [c for c in self._wanted if c not in found]
        extra = [c for c in found if c not in self._wanted]
        if missing or extra:
            raise ValueError(
                f"Class folders in '{directory}' must match classes.txt. "
                f"Missing: {missing or 'none'}. Not in classes.txt: {extra or 'none'}."
            )
        return list(self._wanted), {c: i for i, c in enumerate(self._wanted)}


def eval_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(img_size: int, color_jitter: float = 0.1):
    ops = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),   # a cup seen from above has no "up"
        transforms.RandomRotation(15),
    ]
    if color_jitter > 0:
        ops.append(transforms.ColorJitter(brightness=color_jitter, contrast=color_jitter,
                                          saturation=color_jitter))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def _has_class_dirs(root: Path) -> bool:
    return root.is_dir() and any(e.is_dir() for e in os.scandir(root))


class DataBundle:
    """Everything the trainer needs from data/{train,val[,test]}.

    * val is used for early stopping and hyper-parameter tuning.
    * test (when present) is used only for the final report. Without a test
      folder the report falls back to val and says so (eval_split == "val").
    """

    def __init__(self, data_dir, class_names, img_size=224, workers=2, seed=42, pin_memory=False):
        self.data_dir = Path(data_dir)
        self.class_names = list(class_names)
        self.img_size = img_size
        self.workers = workers
        self.seed = seed
        self.pin_memory = pin_memory

        self.train_root = self.data_dir / "train"
        self.val_root = self.data_dir / "val"
        self.test_root = self.data_dir / "test"
        for root in (self.train_root, self.val_root):
            if not root.is_dir():
                raise FileNotFoundError(
                    f"'{root}' not found. Expected data/train/<grade>/ and data/val/<grade>/ "
                    f"(run split_dataset.py to create them from one folder of images)."
                )

        probe = OrderedImageFolder(self.train_root, self.class_names)
        self.train_targets = np.array(probe.targets)
        self.n_train = len(probe)

        self.val_ds = OrderedImageFolder(self.val_root, self.class_names,
                                         transform=eval_transform(img_size))
        if _has_class_dirs(self.test_root):
            self.eval_ds = OrderedImageFolder(self.test_root, self.class_names,
                                              transform=eval_transform(img_size))
            self.eval_split = "test"
        else:
            self.eval_ds = self.val_ds
            self.eval_split = "val"
        self.n_val = len(self.val_ds)
        self.n_eval = len(self.eval_ds)

    def _loader_kwargs(self, persistent: bool):
        kw = dict(num_workers=self.workers, pin_memory=self.pin_memory)
        if self.workers > 0:
            kw["persistent_workers"] = persistent
        return kw

    def class_weights(self) -> torch.Tensor:
        n_classes = len(self.class_names)
        counts = np.bincount(self.train_targets, minlength=n_classes)
        weights = counts.sum() / (n_classes * np.maximum(counts, 1))
        return torch.tensor(weights, dtype=torch.float32)

    def train_loader(self, batch_size: int, color_jitter: float = 0.1, persistent: bool = True):
        ds = OrderedImageFolder(self.train_root, self.class_names,
                                transform=train_transform(self.img_size, color_jitter))
        # A last batch of one sample crashes BatchNorm layers in training mode.
        drop_last = len(ds) > batch_size and len(ds) % batch_size == 1
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=drop_last,
                          generator=gen, **self._loader_kwargs(persistent))

    def val_loader(self, batch_size: int = 64, persistent: bool = True):
        return DataLoader(self.val_ds, batch_size=batch_size, shuffle=False,
                          **self._loader_kwargs(persistent))

    def eval_loader(self, batch_size: int = 64):
        return DataLoader(self.eval_ds, batch_size=batch_size, shuffle=False,
                          **self._loader_kwargs(False))

    def train_plain_loader(self, batch_size: int = 64):
        """Training images without augmentation (used for the SVM / RF baselines)."""
        ds = OrderedImageFolder(self.train_root, self.class_names,
                                transform=eval_transform(self.img_size))
        return DataLoader(ds, batch_size=batch_size, shuffle=False, **self._loader_kwargs(False))


def dataset_summary(data_dir, class_names) -> dict:
    """Image counts per split and class, for the training UI."""
    data_dir = Path(data_dir)
    splits, issues = {}, []
    for split in ("train", "val", "test"):
        root = data_dir / split
        if not root.is_dir():
            splits[split] = None
            continue
        counts = {}
        for name in class_names:
            folder = root / name
            if folder.is_dir():
                counts[name] = sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
            else:
                counts[name] = None
        unexpected = sorted(e.name for e in os.scandir(root) if e.is_dir() and e.name not in class_names)
        splits[split] = {"counts": counts, "unexpected": unexpected}
        for name, n in counts.items():
            if n is None:
                issues.append(f"{split}/{name} folder is missing")
            elif n == 0 and split != "test":
                issues.append(f"{split}/{name} has no images")
        if unexpected:
            issues.append(f"{split} has folders not listed in classes.txt: {', '.join(unexpected)}")
    for split in ("train", "val"):
        if splits[split] is None:
            issues.append(f"data/{split} folder is missing")
    return {"splits": splits, "issues": issues, "has_test": splits.get("test") is not None}
