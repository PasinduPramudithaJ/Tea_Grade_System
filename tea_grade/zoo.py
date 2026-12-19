"""Model builders for the five supported architectures."""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

from .config import MODEL_REGISTRY

# The replacement heads are deliberately identical to the ones in the existing
# app.py (plain Linear / 1x1 Conv), so saved state_dicts stay loadable there.


def build_model(key: str, num_classes: int, pretrained: bool = True, dropout: float | None = None):
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{key}'. Choose from: {', '.join(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[key]
    weights = getattr(tvm, spec["weights"]).IMAGENET1K_V1 if pretrained else None
    model = getattr(tvm, spec["builder"])(weights=weights)

    if key in ("resnet18", "shufflenetv2"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif key in ("efficientnetb0", "mobilenetv2"):
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif key == "squeezenet":
        model.classifier[1] = nn.Conv2d(model.classifier[1].in_channels, num_classes, kernel_size=1)

    if dropout is not None:
        set_head_dropout(model, key, dropout)
    return model


def set_head_dropout(model, key: str, p: float):
    """Tunable dropout in front of the classifier without changing state_dict keys."""
    p = float(p)
    if key in ("efficientnetb0", "mobilenetv2", "squeezenet"):
        model.classifier[0].p = p          # these heads already start with a Dropout layer
    else:
        def _dropout(module, args):        # resnet18 / shufflenetv2: add it as a pre-hook
            return (F.dropout(args[0], p=p, training=module.training),)
        model.fc.register_forward_pre_hook(_dropout)


def head_layer(model, key: str):
    return model.fc if key in ("resnet18", "shufflenetv2") else model.classifier[1]


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


@torch.inference_mode()
def measure_latency(model, device, img_size: int, runs: int = 20, warmup: int = 3) -> float:
    """Average single-image forward time in milliseconds."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000.0
