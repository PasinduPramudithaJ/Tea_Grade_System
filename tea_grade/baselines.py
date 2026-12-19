"""SVM and Random Forest baselines on frozen ImageNet ResNet18 features."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models as tvm


@torch.inference_mode()
def _extract(net, loader, device):
    feats, labels = [], []
    for imgs, y in loader:
        feats.append(net(imgs.to(device)).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def run_baselines(bundle, device, pretrained=True, seed=42, cache_path=None, refresh=False, log=print):
    """Train a linear SVM and a random forest on ResNet18 features.

    Features are extracted once per run (not once per model) from un-augmented
    images, and the result is cached so training a single model later does not
    repeat the work. The cache key covers dataset size, split and image size;
    pass refresh=True after replacing images without changing their number.
    """
    key = f"{bundle.n_train}-{bundle.n_eval}-{bundle.eval_split}-{bundle.img_size}-{int(pretrained)}-{seed}"
    if cache_path and not refresh and Path(cache_path).exists():
        try:
            cached = json.loads(Path(cache_path).read_text())
            if cached.get("key") == key:
                log("Baselines: reusing cached SVM / Random Forest results")
                return cached
        except (OSError, ValueError):
            pass

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.svm import SVC

    log("Baselines: extracting ResNet18 features and fitting SVM + Random Forest ...")
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = tvm.resnet18(weights=weights)
    net.fc = nn.Identity()
    net = net.to(device).eval()
    x_train, y_train = _extract(net, bundle.train_plain_loader(), device)
    x_eval, y_eval = _extract(net, bundle.eval_loader(), device)
    del net

    svm = SVC(kernel="linear").fit(x_train, y_train)
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed).fit(x_train, y_train)
    result = dict(key=key, svm_acc=float(accuracy_score(y_eval, svm.predict(x_eval))),
                  rf_acc=float(accuracy_score(y_eval, rf.predict(x_eval))),
                  eval_split=bundle.eval_split, feature_extractor="ResNet18 (ImageNet, frozen)")
    log(f"Baselines: SVM {result['svm_acc']:.4f} | Random Forest {result['rf_acc']:.4f}")
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(result, indent=2))
    return result
