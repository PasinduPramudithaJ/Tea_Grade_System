"""Hyper-parameter search with Optuna (TPE sampler + median pruning)."""
from __future__ import annotations

import gc
import warnings
from dataclasses import replace

import torch

from .engine import TrainParams, fit, set_seed
from .zoo import build_model

SEARCH_SPACE_DOC = {
    "optimizer": "adam | adamw | sgd",
    "lr": "1e-5 .. 1e-3 (adam, adamw) or 1e-3 .. 1e-1 (sgd), log scale",
    "weight_decay": "1e-6 .. 1e-2, log scale",
    "batch_size": "16 | 32 | 64",
    "dropout": "0.0 .. 0.5, step 0.1",
    "label_smoothing": "0.0 .. 0.15, step 0.05",
    "color_jitter": "0.0 | 0.1 | 0.2",
}


def _suggest(trial) -> dict:
    optimizer = trial.suggest_categorical("optimizer", ["adam", "adamw", "sgd"])
    if optimizer == "sgd":
        lr = trial.suggest_float("lr_sgd", 1e-3, 1e-1, log=True)
    else:
        lr = trial.suggest_float("lr_adam", 1e-5, 1e-3, log=True)
    return dict(
        optimizer=optimizer,
        lr=lr,
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
        dropout=round(trial.suggest_float("dropout", 0.0, 0.5, step=0.1), 2),
        label_smoothing=round(trial.suggest_float("label_smoothing", 0.0, 0.15, step=0.05), 2),
        color_jitter=trial.suggest_categorical("color_jitter", [0.0, 0.1, 0.2]),
    )


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def tune_model(key, base: TrainParams, bundle, device, pretrained=True, n_trials=12,
               trial_epochs=8, timeout_min=None, seed=42, on_trial=None, log=print):
    """Search for good hyper-parameters for one architecture.

    Each trial trains for at most `trial_epochs` epochs with a short early-stopping
    patience and is scored by its best validation loss. Unpromising trials are
    pruned after a few epochs, which is where most of the time is saved.
    Returns (best_params: dict, info: dict).
    """
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("Hyper-parameter tuning needs Optuna:  pip install optuna") from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n_classes = len(bundle.class_names)
    class_weights = bundle.class_weights()

    def objective(trial):
        resolved = _suggest(trial)
        trial.set_user_attr("resolved", resolved)
        params = replace(base, epochs=trial_epochs, patience=min(3, base.patience), **resolved)
        set_seed(seed + trial.number)
        model = train_loader = val_loader = None
        try:
            train_loader = bundle.train_loader(params.batch_size, params.color_jitter, persistent=False)
            val_loader = bundle.val_loader(persistent=False)
            model = build_model(key, n_classes, pretrained=pretrained, dropout=params.dropout).to(device)

            def report(rec):
                trial.report(rec["val_loss"], rec["epoch"])
                if trial.should_prune():
                    raise optuna.TrialPruned()

            result = fit(model, train_loader, val_loader, params, device,
                         class_weights=class_weights, on_epoch=report, log=lambda *_: None)
            return result["best_val_loss"]
        except RuntimeError as exc:
            if _is_oom(exc):
                log(f"  trial {trial.number}: out of GPU memory with batch size "
                    f"{params.batch_size}, skipping")
                raise optuna.TrialPruned()
            raise
        finally:
            del model, train_loader, val_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def callback(study, trial):
        value = trial.value if trial.value is not None else float("nan")
        log(f"  trial {trial.number + 1:>2}/{n_trials}  {trial.state.name.lower():<9} "
            f"val loss {value:.4f}  {trial.user_attrs.get('resolved', {})}")
        if on_trial:
            on_trial(dict(trial=trial.number + 1, of=n_trials, state=trial.state.name.lower(),
                          value=None if trial.value is None else float(trial.value),
                          best=float(study.best_value) if _has_complete(study) else None,
                          params=trial.user_attrs.get("resolved", {})))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials,
                   timeout=None if not timeout_min else timeout_min * 60,
                   callbacks=[callback], gc_after_trial=True)

    trials = [dict(number=t.number, value=None if t.value is None else float(t.value),
                   state=t.state.name.lower(), params=t.user_attrs.get("resolved", {}))
              for t in study.trials]
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        log("  no trial finished; keeping the default hyper-parameters")
        return {}, dict(trials=trials, best_value=None, importances={})

    best = study.best_trial
    importances = {}
    if len(completed) >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                importances = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:      # importance needs some variety between trials
            importances = {}
    return dict(best.user_attrs["resolved"]), dict(
        trials=trials, best_value=float(best.value), best_trial=best.number, importances=importances)


def _has_complete(study) -> bool:
    import optuna
    return any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
