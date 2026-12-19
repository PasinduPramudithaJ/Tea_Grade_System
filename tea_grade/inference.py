"""Loads trained grade models and predicts from a PIL image."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .config import IMAGENET_MEAN, IMAGENET_STD, MODEL_REGISTRY, TASK
from .dataio import eval_transform, load_class_names
from .zoo import build_model


class GradePredictor:
    def __init__(self, models_dir, classes_file, device=None):
        self.models_dir = Path(models_dir)
        self.classes_file = Path(classes_file)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache = {}
        self._lock = threading.RLock()

    # -- discovery
    def _weights_path(self, key):
        return self.models_dir / f"{key}_{TASK}.pth"

    def _meta(self, key) -> dict:
        path = self.models_dir / f"{key}_{TASK}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def available(self) -> list[dict]:
        items = []
        for key, spec in MODEL_REGISTRY.items():
            if not self._weights_path(key).exists():
                continue
            meta = self._meta(key)
            items.append(dict(key=key, label=spec["label"], metrics=meta.get("metrics", {}),
                              trained_at=meta.get("trained_at"), eval_split=meta.get("eval_split"),
                              classes=meta.get("classes")))
        return items

    # -- loading
    def _load(self, key):
        path = self._weights_path(key)
        if not path.exists():
            raise FileNotFoundError(f"No trained weights for '{key}' ({path.name}). Train it first.")
        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._cache.get(key)
            if cached and cached["mtime"] == mtime:      # reload automatically after retraining
                return cached
            meta = self._meta(key)
            classes = meta.get("classes") or load_class_names(self.classes_file)
            model = build_model(key, len(classes), pretrained=False)
            model.load_state_dict(torch.load(path, map_location=self.device))
            model.to(self.device).eval()
            cached = dict(mtime=mtime, model=model, classes=classes,
                          transform=eval_transform(int(meta.get("img_size", 224))))
            self._cache[key] = cached
            return cached

    # -- prediction
    def predict(self, pil_img, key) -> dict:
        c = self._load(key)
        x = c["transform"](pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        with self._lock, torch.inference_mode():
            start = time.perf_counter()
            probs = torch.softmax(c["model"](x).float(), dim=1)[0].cpu().numpy()
            ms = (time.perf_counter() - start) * 1000
        top = int(probs.argmax())
        return dict(model=key, label=MODEL_REGISTRY[key]["label"], prediction=c["classes"][top],
                    confidence=float(probs[top]), latency_ms=round(ms, 1),
                    probabilities={n: float(p) for n, p in zip(c["classes"], probs)})

    def predict_all(self, pil_img) -> dict:
        results = []
        for item in self.available():
            try:
                results.append(self.predict(pil_img, item["key"]))
            except Exception as exc:                      # one broken checkpoint must not hide the rest
                results.append(dict(model=item["key"], label=item["label"], error=str(exc)))
        ok = [r for r in results if "error" not in r]
        summary = None
        if ok:
            classes = list(ok[0]["probabilities"])
            mean = np.mean([[r["probabilities"][c] for c in classes] for r in ok], axis=0)
            votes = {}
            for r in ok:
                votes[r["prediction"]] = votes.get(r["prediction"], 0) + 1
            top = classes[int(mean.argmax())]
            summary = dict(ensemble_prediction=top, ensemble_confidence=float(mean.max()),
                           ensemble_probabilities={c: float(p) for c, p in zip(classes, mean)},
                           agreement=votes.get(top, 0) / len(ok), votes=votes, n_models=len(ok))
        return dict(models=results, summary=summary)
