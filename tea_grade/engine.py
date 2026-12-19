"""Training loop with early stopping, evaluation and metrics."""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn

from .zoo import head_layer


@dataclass
class TrainParams:
    epochs: int = 50
    patience: int = 7
    min_delta: float = 1e-3
    monitor: str = "val_loss"
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    dropout: float = 0.2
    label_smoothing: float = 0.05
    color_jitter: float = 0.1
    img_size: int = 224
    use_amp: bool = True
    class_weights: bool = True

    def as_dict(self):
        return asdict(self)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):          # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def make_optimizer(model, p: TrainParams):
    name = p.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=p.lr, weight_decay=p.weight_decay,
                               momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer '{p.optimizer}'")


@torch.inference_mode()
def evaluate_loss_acc(model, loader, criterion, device, amp: bool):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(imgs)
            loss = criterion(out.float(), labels)
        loss_sum += loss * labels.size(0)
        correct += (out.argmax(1) == labels).sum()
        total += labels.size(0)
    return loss_sum.item() / total, 100.0 * correct.item() / total


def fit(model, train_loader, val_loader, params: TrainParams, device, class_weights=None,
        on_epoch=None, save_path=None, log=print):
    """Train with early stopping and return the best weights (restored into `model`).

    Early stopping and checkpointing watch the same quantity (params.monitor).
    The original script saved on val accuracy but stopped on val loss, so the
    saved model and the stopping rule could disagree.

    on_epoch(record) is called after every epoch; it may raise (e.g. Optuna's
    TrialPruned) to abort training.
    """
    amp = bool(params.use_amp and device.type == "cuda")
    scaler = make_scaler(amp)
    weight = class_weights.to(device) if (class_weights is not None and params.class_weights) else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=params.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()   # plain CE so val loss is comparable across settings
    optimizer = make_optimizer(model, params)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, params.patience // 3))

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "lr", "epoch_time")}
    best_loss, best_acc, best_epoch, best_state = float("inf"), -1.0, 0, None
    bad_epochs = 0
    started = time.time()

    for epoch in range(1, params.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        total = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(imgs)
                loss = criterion(out.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * labels.size(0)       # no per-step GPU sync
            correct += (out.argmax(1) == labels).sum()
            total += labels.size(0)
        train_loss = loss_sum.item() / total
        train_acc = 100.0 * correct.item() / total

        val_loss, val_acc = evaluate_loss_acc(model, val_loader, val_criterion, device, amp)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        if params.monitor == "val_acc":
            improved = (val_acc > best_acc + 1e-9) or (
                abs(val_acc - best_acc) <= 1e-9 and val_loss < best_loss - params.min_delta)
        else:
            improved = val_loss < best_loss - params.min_delta
        if improved:
            best_loss, best_acc, best_epoch, bad_epochs = val_loss, val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path:
                _atomic_save(best_state, save_path)
        else:
            bad_epochs += 1

        rec = dict(epoch=epoch, epochs=params.epochs, train_loss=train_loss, val_loss=val_loss,
                   train_acc=train_acc, val_acc=val_acc, lr=lr_now,
                   epoch_time=time.time() - t0, improved=improved)
        for k in history:
            history[k].append(rec[k])
        log(f"Epoch [{epoch:>3}/{params.epochs}] train acc {train_acc:6.2f}% | val acc {val_acc:6.2f}% | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | lr {lr_now:.2e} | "
            f"{rec['epoch_time']:.1f}s{' *' if improved else ''}")
        if on_epoch:
            on_epoch(rec)

        if bad_epochs >= params.patience:
            log(f"Early stopping: no improvement for {params.patience} epochs "
                f"(best epoch {best_epoch}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(history=history, best_epoch=best_epoch, best_val_loss=best_loss,
                best_val_acc=best_acc, epochs_ran=len(history["val_loss"]),
                stopped_early=len(history["val_loss"]) < params.epochs,
                train_seconds=time.time() - started)


def _atomic_save(state_dict, path):
    """Write to a temp file first so the UI never loads a half-written checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def predict_full(model, key: str, loader, device):
    """One pass that returns labels, predictions, probabilities and penultimate features."""
    model.eval()
    buf = {}
    handle = head_layer(model, key).register_forward_hook(lambda m, inp, out: buf.__setitem__("f", inp[0]))
    labels, probs, feats = [], [], []
    try:
        for imgs, y in loader:
            logits = model(imgs.to(device, non_blocking=True))
            probs.append(torch.softmax(logits.float(), dim=1).cpu())
            f = buf["f"].float()
            if f.ndim == 4:                      # SqueezeNet: feature map -> global average
                f = f.mean(dim=(2, 3))
            feats.append(f.flatten(1).cpu())
            labels.append(y)
    finally:
        handle.remove()
    probs = torch.cat(probs).numpy()
    return dict(labels=torch.cat(labels).numpy(), preds=probs.argmax(1), probs=probs,
                feats=torch.cat(feats).numpy())


def compute_metrics(labels, preds, class_names):
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 f1_score, jaccard_score, precision_score, recall_score)
    idx = list(range(len(class_names)))
    kw = dict(labels=idx, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, average="weighted", **kw)),
        "recall": float(recall_score(labels, preds, average="weighted", **kw)),
        "f1": float(f1_score(labels, preds, average="weighted", **kw)),
        "f1_macro": float(f1_score(labels, preds, average="macro", **kw)),
        "iou": float(jaccard_score(labels, preds, average="weighted", **kw)),
    }
    report = classification_report(labels, preds, labels=idx, target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=idx)
    return metrics, report, cm
