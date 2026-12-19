"""High-resolution evaluation graphs.

Every figure is saved to disk (PNG, 14 x 9 inch at 300 dpi by default, i.e. roughly
3500 x 2400 pixels once margins are trimmed) using a headless backend, so training can run on a server or
be started from the UI without any window popping up.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import seaborn as sns                    # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401  (registers the 3-D projection)

FIG = (14, 9)
SQUARE = (11, 10)
GREEN, AMBER, BRICK, GREY = "#2f6b4f", "#c48a1d", "#a23b2a", "#8a948e"


def apply_style():
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 17,
        "legend.fontsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _int_x(ax):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _palette(n):
    return sns.color_palette("deep", n)


def _save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _t(ctx, text):
    return f"{text} - {ctx['label']}"


# ----------------------------------------------------------------- per-model plots
def _confusion(ctx, path, dpi, normalize=False):
    names, cm = ctx["class_names"], ctx["cm"]
    data = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=SQUARE)
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", ax=ax, square=True,
                xticklabels=names, yticklabels=names, annot_kws={"size": 26}, linewidths=1,
                linecolor="white", vmin=0, vmax=1 if normalize else None, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_title(_t(ctx, "Normalised confusion matrix" if normalize else "Confusion matrix"))
    _save(fig, path, dpi)


def _curve(ctx, path, dpi, kind):
    h = ctx["history"]
    epochs = np.arange(1, len(h["val_loss"]) + 1)
    train, val = (h["train_acc"], h["val_acc"]) if kind == "acc" else (h["train_loss"], h["val_loss"])
    fig, ax = plt.subplots(figsize=FIG)
    ax.plot(epochs, train, marker="o", lw=2.5, ms=8, color=GREEN, label="Train")
    ax.plot(epochs, val, marker="s", lw=2.5, ms=8, color=AMBER, label="Validation")
    if ctx.get("best_epoch"):
        ax.axvline(ctx["best_epoch"], ls="--", lw=1.8, color=GREY, label=f"Best epoch ({ctx['best_epoch']})")
    _int_x(ax)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)" if kind == "acc" else "Loss")
    ax.set_title(_t(ctx, "Accuracy curve" if kind == "acc" else "Loss curve"))
    ax.legend()
    _save(fig, path, dpi)


def _radar(ctx, path, dpi):
    names, report = ctx["class_names"], ctx["report"]
    series = {m: [report[c][key] for c in names]
              for m, key in (("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1-score"))}
    angles = np.linspace(0, 2 * np.pi, len(names), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=SQUARE)
    ax = fig.add_subplot(111, polar=True)
    for (label, vals), color in zip(series.items(), (GREEN, AMBER, BRICK)):
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, lw=3, label=label, color=color)
        ax.fill(angles, v, alpha=0.08, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(names, fontsize=18)
    ax.set_ylim(0, 1.05)
    ax.set_title(_t(ctx, "Per-class precision, recall and F1"), pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    _save(fig, path, dpi)


def _baselines(ctx, path, dpi):
    b = ctx.get("baselines")
    if not b:
        return False
    methods = [ctx["label"], "SVM (linear)", "Random forest"]
    scores = [ctx["metrics"]["accuracy"], b["svm_acc"], b["rf_acc"]]
    fig, ax = plt.subplots(figsize=FIG)
    bars = ax.bar(methods, scores, color=[GREEN, AMBER, GREY], width=0.55)
    ax.bar_label(bars, fmt="%.3f", fontsize=16, padding=4)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title(_t(ctx, "Fine-tuned CNN vs classical ML"))
    ax.text(0.5, -0.1, f"SVM and RF use frozen ImageNet ResNet18 features ({b['eval_split']} split)",
            transform=ax.transAxes, ha="center", fontsize=13, color=GREY)
    _save(fig, path, dpi)


def _confidence_box(ctx, path, dpi):
    names = ctx["class_names"]
    conf = ctx["probs"].max(axis=1)
    df = pd.DataFrame({
        "True grade": [names[i] for i in ctx["labels"]],
        "Confidence": conf,
        "Outcome": np.where(ctx["labels"] == ctx["preds"], "Correct", "Incorrect"),
    })
    fig, ax = plt.subplots(figsize=FIG)
    sns.boxplot(data=df, x="True grade", y="Confidence", order=names, color="#dbe4de",
                fliersize=0, ax=ax)
    sns.stripplot(data=df, x="True grade", y="Confidence", order=names, hue="Outcome",
                  palette={"Correct": GREEN, "Incorrect": BRICK}, size=8, alpha=0.8, ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(_t(ctx, "Prediction confidence by true grade"))
    _save(fig, path, dpi)


def _hist(ctx, path, dpi, kind):
    h = ctx["history"]
    train, val = (h["train_acc"], h["val_acc"]) if kind == "acc" else (h["train_loss"], h["val_loss"])
    bins = int(min(12, max(3, len(train))))
    fig, ax = plt.subplots(figsize=FIG)
    ax.hist(train, bins=bins, alpha=0.65, color=GREEN, label="Train", edgecolor="white")
    ax.hist(val, bins=bins, alpha=0.65, color=AMBER, label="Validation", edgecolor="white")
    ax.set_xlabel("Accuracy (%)" if kind == "acc" else "Loss")
    ax.set_ylabel("Number of epochs")
    ax.set_title(_t(ctx, "Accuracy distribution over epochs" if kind == "acc" else "Loss distribution over epochs"))
    ax.legend()
    _save(fig, path, dpi)


def _epoch_time(ctx, path, dpi):
    times = ctx["history"]["epoch_time"]       # measured, not simulated
    fig, ax = plt.subplots(figsize=FIG)
    ax.bar(np.arange(1, len(times) + 1), times, color=GREEN)
    ax.axhline(np.mean(times), ls="--", color=AMBER, lw=2, label=f"Mean {np.mean(times):.1f} s")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.set_title(_t(ctx, "Time per epoch"))
    ax.legend()
    _save(fig, path, dpi)


def _cumulative(ctx, path, dpi):
    correct = np.cumsum(ctx["labels"] == ctx["preds"])
    fig, ax = plt.subplots(figsize=FIG)
    ax.plot(np.arange(1, len(correct) + 1), correct, lw=3, color=GREEN, label="Correct predictions")
    ax.plot([1, len(correct)], [1, len(correct)], ls="--", color=GREY, label="All correct")
    ax.set_xlabel("Images evaluated")
    ax.set_ylabel("Cumulative correct")
    ax.set_title(_t(ctx, "Cumulative correct predictions"))
    ax.legend()
    _save(fig, path, dpi)


def _pie(ctx, path, dpi):
    names = ctx["class_names"]
    counts = np.bincount(ctx["preds"], minlength=len(names))
    keep = counts > 0
    fig, ax = plt.subplots(figsize=SQUARE)
    ax.pie(counts[keep], labels=np.array(names)[keep], autopct="%1.1f%%", startangle=90,
           colors=_palette(len(names)), textprops={"fontsize": 18},
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title(_t(ctx, "Predicted grade distribution"))
    _save(fig, path, dpi)


def _fp_fn(ctx, path, dpi):
    cm, names = ctx["cm"], ctx["class_names"]
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=FIG)
    b1 = ax.bar(x - 0.2, fp, width=0.4, color=AMBER, label="False positives")
    b2 = ax.bar(x + 0.2, fn, width=0.4, color=BRICK, label="False negatives")
    ax.bar_label(b1, padding=3, fontsize=14)
    ax.bar_label(b2, padding=3, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Images")
    ax.set_title(_t(ctx, "False positives and false negatives per grade"))
    ax.legend()
    _save(fig, path, dpi)


def _one_hot(ctx):
    return np.eye(len(ctx["class_names"]))[ctx["labels"]]


def _roc(ctx, path, dpi):
    from sklearn.metrics import auc, roc_curve
    y, probs, names = _one_hot(ctx), ctx["probs"], ctx["class_names"]
    fig, ax = plt.subplots(figsize=SQUARE)
    for i, (name, color) in enumerate(zip(names, _palette(len(names)))):
        if y[:, i].sum() in (0, len(y)):
            continue
        fpr, tpr, _ = roc_curve(y[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=3, color=color, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    fpr, tpr, _ = roc_curve(y.ravel(), probs.ravel())
    ax.plot(fpr, tpr, lw=2.5, ls=":", color="black", label=f"Micro-average (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(_t(ctx, "ROC curves"))
    ax.legend(loc="lower right")
    _save(fig, path, dpi)


def _pr(ctx, path, dpi):
    from sklearn.metrics import average_precision_score, precision_recall_curve
    y, probs, names = _one_hot(ctx), ctx["probs"], ctx["class_names"]
    fig, ax = plt.subplots(figsize=SQUARE)
    for i, (name, color) in enumerate(zip(names, _palette(len(names)))):
        if y[:, i].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(y[:, i], probs[:, i])
        ap = average_precision_score(y[:, i], probs[:, i])
        ax.plot(r, p, lw=3, color=color, label=f"{name} (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.set_title(_t(ctx, "Precision-recall curves"))
    ax.legend(loc="lower left")
    _save(fig, path, dpi)


def _auc_bar(ctx, path, dpi):
    from sklearn.metrics import roc_auc_score
    y, probs, names = _one_hot(ctx), ctx["probs"], ctx["class_names"]
    scores = [roc_auc_score(y[:, i], probs[:, i]) if y[:, i].sum() not in (0, len(y)) else 0.0
              for i in range(len(names))]
    fig, ax = plt.subplots(figsize=FIG)
    bars = ax.bar(names, scores, color=GREEN, width=0.55)
    ax.bar_label(bars, fmt="%.3f", fontsize=16, padding=4)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AUC")
    ax.set_title(_t(ctx, "Area under the ROC curve per grade"))
    _save(fig, path, dpi)


def _scatter2d(ctx, path, dpi, method):
    feats, labels, names = ctx["feats"], ctx["labels"], ctx["class_names"]
    if len(feats) < 8:
        return False
    if method == "pca":
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2).fit(feats)
        xy = pca.transform(feats)
        xlab = f"PCA 1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)"
        ylab = f"PCA 2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)"
        title = "PCA feature embedding (2D)"
    else:
        from sklearn.manifold import TSNE
        perplexity = max(2, min(30, (len(feats) - 1) // 3))
        xy = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(feats)
        xlab, ylab, title = "t-SNE 1", "t-SNE 2", "t-SNE feature embedding (2D)"
    fig, ax = plt.subplots(figsize=SQUARE)
    for i, (name, color) in enumerate(zip(names, _palette(len(names)))):
        m = labels == i
        ax.scatter(xy[m, 0], xy[m, 1], s=110, alpha=0.85, color=color, edgecolor="white", label=name)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(_t(ctx, title))
    ax.legend()
    _save(fig, path, dpi)


def _pca3d(ctx, path, dpi):
    from sklearn.decomposition import PCA
    feats, labels, names = ctx["feats"], ctx["labels"], ctx["class_names"]
    if len(feats) < 8 or feats.shape[1] < 3:
        return False
    pca = PCA(n_components=3).fit(feats)
    xyz = pca.transform(feats)
    fig = plt.figure(figsize=SQUARE)
    ax = fig.add_subplot(111, projection="3d")
    for i, (name, color) in enumerate(zip(names, _palette(len(names)))):
        m = labels == i
        ax.scatter(xyz[m, 0], xyz[m, 1], xyz[m, 2], s=80, alpha=0.85, color=color, label=name)
    ax.set_xlabel("PCA 1", labelpad=14)
    ax.set_ylabel("PCA 2", labelpad=14)
    ax.set_zlabel("PCA 3", labelpad=14)
    ax.set_title(_t(ctx, "PCA feature embedding (3D)"), pad=20)
    ax.legend()
    _save(fig, path, dpi)


def _report_heatmap(ctx, path, dpi):
    names, report = ctx["class_names"], ctx["report"]
    rows = list(names) + ["macro avg", "weighted avg"]
    data = pd.DataFrame([[report[r]["precision"], report[r]["recall"], report[r]["f1-score"]] for r in rows],
                        index=[f"{r} (n={int(report[r]['support'])})" for r in rows],
                        columns=["Precision", "Recall", "F1-score"])
    fig, ax = plt.subplots(figsize=(11, 3 + 0.9 * len(rows)))
    sns.heatmap(data, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax,
                annot_kws={"size": 20}, linewidths=1, linecolor="white")
    ax.set_title(_t(ctx, "Classification report"))
    _save(fig, path, dpi)


def _tuning_history(ctx, path, dpi):
    info = ctx.get("tuning")
    if not info or not info.get("trials"):
        return False
    trials = info["trials"]
    done = [(t["number"] + 1, t["value"]) for t in trials if t["state"] == "complete"]
    pruned = [(t["number"] + 1, t["value"]) for t in trials if t["state"] != "complete" and t["value"] is not None]
    fig, ax = plt.subplots(figsize=FIG)
    if done:
        xs, ys = zip(*done)
        ax.scatter(xs, ys, s=130, color=GREEN, label="Completed trial", zorder=3)
        ax.step(xs, np.minimum.accumulate(ys), where="post", lw=2.5, color=AMBER, label="Best so far")
    if pruned:
        xs, ys = zip(*pruned)
        ax.scatter(xs, ys, s=110, color=GREY, marker="x", label="Pruned trial", zorder=3)
    _int_x(ax)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best validation loss")
    ax.set_title(_t(ctx, "Hyper-parameter search progress"))
    ax.legend()
    _save(fig, path, dpi)


def _tuning_importance(ctx, path, dpi):
    info = ctx.get("tuning")
    imp = (info or {}).get("importances")
    if not imp:
        return False
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=FIG)
    bars = ax.barh([k for k, _ in items], [v for _, v in items], color=GREEN)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=14)
    ax.set_xlabel("Relative importance")
    ax.set_title(_t(ctx, "Hyper-parameter importance"))
    _save(fig, path, dpi)


MODEL_PLOTS = [
    ("01_confusion_matrix.png", lambda c, p, d: _confusion(c, p, d)),
    ("02_confusion_matrix_normalised.png", lambda c, p, d: _confusion(c, p, d, normalize=True)),
    ("03_accuracy_curve.png", lambda c, p, d: _curve(c, p, d, "acc")),
    ("04_loss_curve.png", lambda c, p, d: _curve(c, p, d, "loss")),
    ("05_per_class_radar.png", _radar),
    ("06_cnn_vs_classical_ml.png", _baselines),
    ("07_confidence_by_grade.png", _confidence_box),
    ("08_loss_distribution.png", lambda c, p, d: _hist(c, p, d, "loss")),
    ("09_accuracy_distribution.png", lambda c, p, d: _hist(c, p, d, "acc")),
    ("10_epoch_time.png", _epoch_time),
    ("11_cumulative_correct.png", _cumulative),
    ("12_prediction_distribution.png", _pie),
    ("13_false_positives_negatives.png", _fp_fn),
    ("14_roc_curves.png", _roc),
    ("15_precision_recall_curves.png", _pr),
    ("16_auc_per_class.png", _auc_bar),
    ("17_pca_2d.png", lambda c, p, d: _scatter2d(c, p, d, "pca")),
    ("18_tsne_2d.png", lambda c, p, d: _scatter2d(c, p, d, "tsne")),
    ("19_pca_3d.png", _pca3d),
    ("20_classification_report.png", _report_heatmap),
    ("21_tuning_progress.png", _tuning_history),
    ("22_tuning_importance.png", _tuning_importance),
]


def generate_model_plots(ctx: dict, out_dir, dpi=300, log=print) -> list[str]:
    """Create every graph for one trained model. A failing graph never stops the run."""
    apply_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):          # drop graphs from a previous run
        old.unlink()
    made = []
    for name, fn in MODEL_PLOTS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if fn(ctx, out_dir / name, dpi) is False:
                    continue
            made.append(name)
        except Exception as exc:
            plt.close("all")
            log(f"  [warn] graph {name} skipped: {exc}")
    return made


# ----------------------------------------------------------------- cross-model plots
def generate_comparison_plots(rows: list[dict], out_dir, dpi=300, log=print) -> list[str]:
    """rows: one dict per trained model (label, accuracy, precision, recall, f1, iou,
    params, size_mb, latency_ms, train_seconds, best_epoch)."""
    if len(rows) < 2:
        return []
    apply_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    df = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
    made = []

    def run(name, fn):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn(out_dir / name)
            made.append(name)
        except Exception as exc:
            plt.close("all")
            log(f"  [warn] comparison graph {name} skipped: {exc}")

    def metrics_bar(path):
        cols = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                ("f1", "F1-score"), ("iou", "IoU")]
        x = np.arange(len(df))
        width = 0.16
        fig, ax = plt.subplots(figsize=(16, 9))
        for j, (col, label) in enumerate(cols):
            ax.bar(x + (j - 2) * width, df[col], width=width, label=label, color=_palette(5)[j])
        ax.set_xticks(x)
        ax.set_xticklabels(df["label"])
        ax.set_ylim(0, 1.08)
        ax.set_title("Model comparison - evaluation metrics")
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        _save(fig, path, dpi)

    def acc_latency(path):
        fig, ax = plt.subplots(figsize=FIG)
        sizes = 400 + 3500 * df["params"] / df["params"].max()
        ax.scatter(df["latency_ms"], df["accuracy"], s=sizes, alpha=0.65, color=GREEN, edgecolor="white")
        for _, r in df.iterrows():
            ax.annotate(r["label"], (r["latency_ms"], r["accuracy"]), ha="center", va="center", fontsize=13)
        ax.set_xlabel("Inference time per image (ms, batch of 1)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy vs speed (bubble size = parameters)")
        ax.margins(0.2)
        _save(fig, path, dpi)

    def size_bar(path):
        fig, ax = plt.subplots(figsize=FIG)
        bars = ax.bar(df["label"], df["size_mb"], color=AMBER, width=0.55)
        ax.bar_label(bars, labels=[f"{m:.1f} MB\n{p / 1e6:.2f} M params" for m, p in zip(df["size_mb"], df["params"])],
                     fontsize=13, padding=4)
        ax.set_ylabel("Model size (MB, float32)")
        ax.set_ylim(0, df["size_mb"].max() * 1.25)
        ax.set_title("Model size")
        _save(fig, path, dpi)

    def time_bar(path):
        fig, ax = plt.subplots(figsize=FIG)
        bars = ax.bar(df["label"], df["train_seconds"] / 60, color=GREEN, width=0.55)
        ax.bar_label(bars, labels=[f"{s / 60:.1f} min\nbest epoch {int(e)}"
                                   for s, e in zip(df["train_seconds"], df["best_epoch"])],
                     fontsize=13, padding=4)
        ax.set_ylabel("Training time (minutes)")
        ax.set_ylim(0, (df["train_seconds"] / 60).max() * 1.25)
        ax.set_title("Training time until early stopping")
        _save(fig, path, dpi)

    run("90_metrics_comparison.png", metrics_bar)
    run("91_accuracy_vs_speed.png", acc_latency)
    run("92_model_size.png", size_bar)
    run("93_training_time.png", time_bar)
    return made
