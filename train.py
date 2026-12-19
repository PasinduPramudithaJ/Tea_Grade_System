#!/usr/bin/env python3
"""Train tea grade (BOP / BOPF / OP) classifiers.

Examples
    python train.py                                  # all five models, default settings
    python train.py --models resnet18,mobilenetv2    # a subset
    python train.py --tune --trials 15               # Optuna search first, then full training
    python train.py --models efficientnetb0 --epochs 80 --patience 10 --dpi 400

Everything is saved under models/ (weights) and outputs/<model>/ (metrics, graphs).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from tea_grade.baselines import run_baselines
from tea_grade.config import (CLASSES_FILE, DATA_DIR, DEFAULTS, MODEL_KEYS, MODEL_REGISTRY,
                              MODELS_DIR, OUTPUTS_DIR, TASK)
from tea_grade.dataio import DataBundle, load_class_names
from tea_grade.engine import TrainParams, compute_metrics, fit, predict_full, set_seed
from tea_grade.plotting import generate_comparison_plots, generate_model_plots
from tea_grade.tuning import tune_model
from tea_grade.zoo import build_model, count_params, measure_latency, model_size_mb

ALIASES = {"shufflenet": "shufflenetv2", "efficientnet": "efficientnetb0", "mobilenet": "mobilenetv2",
           "resnet": "resnet18", "squeezenet1_0": "squeezenet"}


def parse_models(text: str) -> list[str]:
    if text.strip().lower() == "all":
        return list(MODEL_KEYS)
    keys = []
    for raw in text.split(","):
        key = raw.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        key = ALIASES.get(key, key)
        if key not in MODEL_REGISTRY:
            raise SystemExit(f"Unknown model '{raw}'. Choose from: all, {', '.join(MODEL_KEYS)}")
        if key not in keys:
            keys.append(key)
    return keys


def parse_args():
    d = DEFAULTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="all", help="all, or a comma-separated list (default: all)")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--classes", default=str(CLASSES_FILE))
    p.add_argument("--models-dir", default=str(MODELS_DIR))
    p.add_argument("--output-dir", default=str(OUTPUTS_DIR))
    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=d["epochs"])
    g.add_argument("--patience", type=int, default=d["patience"], help="early stopping patience")
    g.add_argument("--min-delta", type=float, default=d["min_delta"])
    g.add_argument("--monitor", choices=["val_loss", "val_acc"], default=d["monitor"])
    g.add_argument("--batch-size", type=int, default=d["batch_size"])
    g.add_argument("--lr", type=float, default=d["lr"])
    g.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    g.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default=d["optimizer"])
    g.add_argument("--dropout", type=float, default=d["dropout"])
    g.add_argument("--label-smoothing", type=float, default=d["label_smoothing"])
    g.add_argument("--color-jitter", type=float, default=d["color_jitter"])
    g.add_argument("--img-size", type=int, default=d["img_size"])
    g.add_argument("--seed", type=int, default=d["seed"])
    g.add_argument("--workers", type=int, default=None, help="data loader workers (default: auto)")
    g.add_argument("--no-pretrained", action="store_true", help="train from random weights")
    g.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    g.add_argument("--no-class-weights", action="store_true", help="do not re-weight imbalanced grades")
    t = p.add_argument_group("hyper-parameter tuning")
    t.add_argument("--tune", action="store_true", help="search hyper-parameters with Optuna first")
    t.add_argument("--trials", type=int, default=d["trials"], help="trials per model")
    t.add_argument("--trial-epochs", type=int, default=d["trial_epochs"], help="max epochs per trial")
    t.add_argument("--tune-timeout", type=float, default=0, help="minutes per model (0 = no limit)")
    o = p.add_argument_group("outputs")
    o.add_argument("--dpi", type=int, default=d["dpi"], help="graph resolution (default 300)")
    o.add_argument("--no-plots", action="store_true")
    o.add_argument("--no-baselines", action="store_true", help="skip the SVM / Random Forest comparison")
    o.add_argument("--refresh-baselines", action="store_true")
    o.add_argument("--progress-file", default=None, help="JSON-lines progress feed for the UI")
    return p.parse_args()


class Events:
    """Machine-readable progress feed (one JSON object per line) for the training UI."""

    def __init__(self, path):
        self.fh = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(path, "a", encoding="utf-8", buffering=1)

    def emit(self, **kw):
        if self.fh:
            kw["t"] = time.time()
            self.fh.write(json.dumps(kw) + "\n")
            self.fh.flush()


def write_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def train_one(key, index, total, args, base, bundle, device, events, baselines, out_root, models_dir):
    spec = MODEL_REGISTRY[key]
    n_classes = len(bundle.class_names)
    out_dir = Path(out_root) / key
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 64}\n[{index + 1}/{total}] {spec['label']}\n{'=' * 64}", flush=True)
    events.emit(event="model_start", model=key, label=spec["label"], index=index, total=total)

    params = replace(base)
    tuning_info = None
    if args.tune:
        print(f"Tuning: {args.trials} trials, up to {args.trial_epochs} epochs each", flush=True)
        events.emit(event="tune_start", model=key, trials=args.trials)
        best, tuning_info = tune_model(
            key, base, bundle, device, pretrained=not args.no_pretrained, n_trials=args.trials,
            trial_epochs=args.trial_epochs, timeout_min=args.tune_timeout or None, seed=args.seed,
            on_trial=lambda ev: events.emit(event="tune_trial", model=key, **ev),
            log=lambda m: print(m, flush=True))
        params = replace(base, **best)
        write_json(out_dir / "tuning.json", dict(best_params=best, **tuning_info))
        print(f"Best hyper-parameters: {best}", flush=True)
        events.emit(event="tune_done", model=key, best=best)

    print(f"Training with: {params.as_dict()}", flush=True)
    events.emit(event="train_start", model=key, params=params.as_dict())
    set_seed(args.seed)
    model = build_model(key, n_classes, pretrained=not args.no_pretrained,
                        dropout=params.dropout).to(device)
    train_loader = bundle.train_loader(params.batch_size, params.color_jitter)
    val_loader = bundle.val_loader()
    weights_path = Path(models_dir) / f"{key}_{TASK}.pth"

    def on_epoch(rec):
        events.emit(event="epoch", model=key, **{k: rec[k] for k in
                    ("epoch", "epochs", "train_loss", "val_loss", "train_acc", "val_acc", "lr", "epoch_time")})

    result = fit(model, train_loader, val_loader, params, device, class_weights=bundle.class_weights(),
                 on_epoch=on_epoch, save_path=weights_path, log=lambda m: print(m, flush=True))
    if result["best_epoch"] == 0:
        raise RuntimeError("Training never produced a valid checkpoint (the loss became NaN). "
                           "Try a lower learning rate.")
    print(f"Training complete. Best epoch {result['best_epoch']} "
          f"(val loss {result['best_val_loss']:.4f}, val acc {result['best_val_acc']:.2f}%)", flush=True)

    # ---- final evaluation of the best weights
    pred = predict_full(model, key, bundle.eval_loader(), device)
    metrics, report, cm = compute_metrics(pred["labels"], pred["preds"], bundle.class_names)
    from sklearn.metrics import classification_report
    print(f"\nClassification report ({bundle.eval_split} split, {len(pred['labels'])} images):\n"
          + classification_report(pred["labels"], pred["preds"], labels=list(range(n_classes)),
                                  target_names=bundle.class_names, digits=4, zero_division=0), flush=True)
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}", flush=True)

    n_params, size_mb = count_params(model), model_size_mb(model)
    latency_ms = measure_latency(model, device, params.img_size)
    trained_at = datetime.now().isoformat(timespec="seconds")

    record = dict(model=key, label=spec["label"], classes=bundle.class_names, img_size=params.img_size,
                  eval_split=bundle.eval_split, n_eval=int(len(pred["labels"])), metrics=metrics,
                  params=params.as_dict(), tuned=bool(args.tune), best_epoch=result["best_epoch"],
                  epochs_ran=result["epochs_ran"], stopped_early=result["stopped_early"],
                  train_seconds=result["train_seconds"], n_params=n_params, size_mb=size_mb,
                  latency_ms=latency_ms, pretrained=not args.no_pretrained, trained_at=trained_at,
                  baselines=baselines)
    write_json(out_dir / "history.json", result["history"])
    write_json(out_dir / "report.json", report)
    pd.DataFrame(cm, index=bundle.class_names, columns=bundle.class_names).to_csv(out_dir / "confusion_matrix.csv")
    write_json(Path(models_dir) / f"{key}_{TASK}.json", {k: record[k] for k in (
        "model", "classes", "img_size", "metrics", "eval_split", "params", "best_epoch", "trained_at")})

    plots = []
    if not args.no_plots:
        print(f"\nGenerating graphs ({args.dpi} dpi) ...", flush=True)
        events.emit(event="plots_start", model=key)
        ctx = dict(label=spec["label"], class_names=bundle.class_names, history=result["history"],
                   best_epoch=result["best_epoch"], metrics=metrics, report=report, cm=cm,
                   labels=pred["labels"], preds=pred["preds"], probs=pred["probs"], feats=pred["feats"],
                   baselines=baselines, tuning=tuning_info)
        plots = generate_model_plots(ctx, out_dir / "plots", dpi=args.dpi, log=lambda m: print(m, flush=True))
        print(f"Saved {len(plots)} graphs to {out_dir / 'plots'}", flush=True)
    record["plots"] = plots
    write_json(out_dir / "metrics.json", record)
    events.emit(event="model_done", model=key, metrics=metrics, best_epoch=result["best_epoch"],
                epochs_ran=result["epochs_ran"], plots=len(plots))

    del model, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def build_comparison(out_root, dpi, make_plots):
    """Compare every model that has finished training (this run and earlier ones)."""
    rows = []
    for key in MODEL_KEYS:
        path = Path(out_root) / key / "metrics.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        rows.append(dict(key=key, label=r["label"], params=r["n_params"], size_mb=r["size_mb"],
                         latency_ms=r["latency_ms"], train_seconds=r["train_seconds"],
                         best_epoch=r["best_epoch"], epochs_ran=r["epochs_ran"],
                         eval_split=r["eval_split"], trained_at=r["trained_at"], **r["metrics"]))
    if not rows:
        return
    comp = Path(out_root) / "comparison"
    comp.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    df.to_csv(comp / "summary.csv", index=False)
    print("\nModel comparison (sorted by accuracy):")
    print(df[["label", "accuracy", "f1", "iou", "size_mb", "latency_ms", "best_epoch"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    if make_plots:
        made = generate_comparison_plots(rows, comp, dpi=dpi, log=lambda m: print(m, flush=True))
        if made:
            print(f"Saved {len(made)} comparison graphs to {comp}", flush=True)


def run(args, events):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True       # fixed input size, so autotuning pays off
    class_names = load_class_names(args.classes)
    workers = args.workers if args.workers is not None else min(4, os.cpu_count() or 1)
    bundle = DataBundle(args.data_dir, class_names, args.img_size, workers, args.seed,
                        pin_memory=device.type == "cuda")
    keys = parse_models(args.models)
    print(f"Device: {device} | classes: {', '.join(class_names)}")
    print(f"Images: train {bundle.n_train}, val {bundle.n_val}, {bundle.eval_split} (final report) {bundle.n_eval}")
    if bundle.eval_split == "val":
        print("Note: there is no data/test folder, so the final report uses the validation set, "
              "which also drives early stopping. Expect slightly optimistic numbers.")
    print(f"Models: {', '.join(MODEL_REGISTRY[k]['label'] for k in keys)}"
          f"{' | tuning on' if args.tune else ''}", flush=True)

    base = TrainParams(epochs=args.epochs, patience=args.patience, min_delta=args.min_delta,
                       monitor=args.monitor, batch_size=args.batch_size, lr=args.lr,
                       weight_decay=args.weight_decay, optimizer=args.optimizer, dropout=args.dropout,
                       label_smoothing=args.label_smoothing, color_jitter=args.color_jitter,
                       img_size=args.img_size, use_amp=not args.no_amp,
                       class_weights=not args.no_class_weights)
    events.emit(event="run_start", models=keys, tune=args.tune, device=str(device), classes=class_names,
                n_train=bundle.n_train, n_val=bundle.n_val, n_eval=bundle.n_eval,
                eval_split=bundle.eval_split, epochs=args.epochs, trials=args.trials)

    baselines = None
    if not args.no_baselines:
        events.emit(event="baselines_start")
        try:
            baselines = run_baselines(bundle, device, pretrained=not args.no_pretrained, seed=args.seed,
                                      cache_path=Path(args.output_dir) / "baselines.json",
                                      refresh=args.refresh_baselines, log=lambda m: print(m, flush=True))
        except Exception as exc:                    # the baselines are optional extras
            print(f"[warn] baselines skipped: {exc}", flush=True)

    for i, key in enumerate(keys):
        train_one(key, i, len(keys), args, base, bundle, device, events, baselines,
                  args.output_dir, args.models_dir)
    build_comparison(args.output_dir, args.dpi, not args.no_plots)
    events.emit(event="run_done")
    print("\nAll done.", flush=True)


def main():
    args = parse_args()
    events = Events(args.progress_file)
    try:
        run(args, events)
    except Exception as exc:
        events.emit(event="error", message=str(exc))
        raise


if __name__ == "__main__":
    main()
