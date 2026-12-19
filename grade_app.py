#!/usr/bin/env python3
"""Web UI for tea grade classification.

    python grade_app.py                 # then open http://127.0.0.1:5000

Tabs: test a liquor photo with any trained model, train / tune models from the browser,
and browse metrics and graphs. Training runs train.py as a background process, so the
page stays responsive and a job survives a browser refresh.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from tea_grade.config import (BASE_DIR, CLASSES_FILE, DATA_DIR, DEFAULTS, GRADE_INFO, MODEL_REGISTRY,
                              MODELS_DIR, OUTPUTS_DIR)
from tea_grade.dataio import dataset_summary, load_class_names
from tea_grade.inference import GradePredictor
from tea_grade.preprocess import png_data_url, prepare_image

STATIC_DIR = BASE_DIR / "static"
JOBS_DIR = OUTPUTS_DIR / "jobs"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
predictor = GradePredictor(MODELS_DIR, CLASSES_FILE)


def error(message, status=400):
    return jsonify(error=message), status


@app.errorhandler(413)
def too_large(_):
    return error("That image is larger than 25 MB.", 413)


# ------------------------------------------------------------------ pages and config
@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(OUTPUTS_DIR, filename)


@app.get("/api/config")
def api_config():
    return jsonify(classes=load_class_names(CLASSES_FILE), grade_info=GRADE_INFO, defaults=DEFAULTS,
                   models=[dict(key=k, label=v["label"]) for k, v in MODEL_REGISTRY.items()],
                   device=str(predictor.device))


@app.get("/api/dataset")
def api_dataset():
    try:
        return jsonify(dataset_summary(DATA_DIR, load_class_names(CLASSES_FILE)))
    except Exception as exc:
        return error(str(exc), 500)


@app.get("/api/models")
def api_models():
    avail = predictor.available()
    best = max(avail, key=lambda m: m["metrics"].get("accuracy", 0), default=None)
    return jsonify(models=avail, best=best["key"] if best else None)


# ------------------------------------------------------------------ prediction
@app.post("/api/predict")
def api_predict():
    upload = request.files.get("file")
    if upload is None:
        return error("Choose an image first.")
    img = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return error("That file could not be read as an image. Use JPG, PNG or WebP.")
    avail = predictor.available()
    if not avail:
        return error("No trained models yet. Train one in the Train models tab first.", 409)
    try:
        prep = prepare_image(img, request.form.get("type", "raw"))
    except ValueError as exc:
        return error(str(exc), 422)

    keys = [m["key"] for m in avail]
    key = request.form.get("model")
    if key not in keys:
        key = max(avail, key=lambda m: m["metrics"].get("accuracy", 0))["key"]
    try:
        payload = predictor.predict(prep["pil"], key)
        payload.update(crop=png_data_url(prep["crop_png"]), circle=prep["circle"], swatch=prep["swatch"],
                       image_size=list(prep["size"]), mode=request.form.get("type", "raw"))
        if request.form.get("compare") in ("1", "true", "on"):
            payload["compare"] = predictor.predict_all(prep["pil"])
    except Exception as exc:
        return error(f"Prediction failed: {exc}", 500)
    return jsonify(payload)


# ------------------------------------------------------------------ training jobs
def _number(data, name, lo, hi, cast=float):
    try:
        value = cast(data.get(name, DEFAULTS.get(name)))
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be a number.")
    if not lo <= value <= hi:
        raise ValueError(f"'{name}' must be between {lo} and {hi}.")
    return value


def build_train_command(data: dict) -> list[str]:
    """Turn the form into a train.py command. Every value is validated and passed as a
    separate argument (no shell), so the form cannot inject anything."""
    models = [m for m in data.get("models", []) if m in MODEL_REGISTRY]
    if not models:
        raise ValueError("Select at least one model.")
    optimizer = data.get("optimizer", DEFAULTS["optimizer"])
    monitor = data.get("monitor", DEFAULTS["monitor"])
    if optimizer not in ("adam", "adamw", "sgd"):
        raise ValueError("Unknown optimizer.")
    if monitor not in ("val_loss", "val_acc"):
        raise ValueError("Unknown early stopping metric.")
    cmd = [sys.executable, "-u", str(BASE_DIR / "train.py"), "--models", ",".join(models),
           "--epochs", str(_number(data, "epochs", 1, 500, int)),
           "--patience", str(_number(data, "patience", 1, 100, int)),
           "--min-delta", str(_number(data, "min_delta", 0, 1)),
           "--monitor", monitor, "--optimizer", optimizer,
           "--batch-size", str(_number(data, "batch_size", 2, 256, int)),
           "--lr", str(_number(data, "lr", 1e-7, 1)),
           "--weight-decay", str(_number(data, "weight_decay", 0, 1)),
           "--dropout", str(_number(data, "dropout", 0, 0.9)),
           "--label-smoothing", str(_number(data, "label_smoothing", 0, 0.5)),
           "--color-jitter", str(_number(data, "color_jitter", 0, 0.5)),
           "--img-size", str(_number(data, "img_size", 64, 512, int)),
           "--dpi", str(_number(data, "dpi", 50, 600, int)),
           "--seed", str(_number(data, "seed", 0, 2 ** 31 - 1, int))]
    if data.get("tune"):
        cmd += ["--tune", "--trials", str(_number(data, "trials", 1, 200, int)),
                "--trial-epochs", str(_number(data, "trial_epochs", 1, 50, int))]
    if data.get("pretrained", True) is False:
        cmd.append("--no-pretrained")
    if data.get("amp", True) is False:
        cmd.append("--no-amp")
    if data.get("baselines", True) is False:
        cmd.append("--no-baselines")
    if data.get("class_weights", True) is False:
        cmd.append("--no-class-weights")
    return cmd


class TrainJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.id = None
        self.dir = None
        self.started = self.finished = None
        self.stopped = False
        self.request = None
        self._log = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd, request_data):
        with self.lock:
            if self.running():
                raise RuntimeError("A training job is already running. Stop it or wait for it to finish.")
            self.id = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.dir = JOBS_DIR / self.id
            self.dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            self._log = open(self.dir / "log.txt", "wb")
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            self.proc = subprocess.Popen(cmd + ["--progress-file", str(self.dir / "progress.jsonl")],
                                         cwd=BASE_DIR, stdout=self._log, stderr=subprocess.STDOUT,
                                         env=env, creationflags=flags)
            self.started, self.finished, self.stopped = time.time(), None, False
            self.request = request_data

    def stop(self):
        with self.lock:
            if not self.running():
                return False
            self.stopped = True
            self.proc.terminate()
            return True

    def state(self):
        if self.proc is None:
            return "idle"
        if self.proc.poll() is None:
            return "running"
        if self.finished is None:
            self.finished = time.time()
            if self._log:
                self._log.close()
        if self.stopped:
            return "stopped"
        return "finished" if self.proc.returncode == 0 else "failed"


job = TrainJob()


def _read_events(path):
    events = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass            # a half-written last line
    except OSError:
        pass
    return events


def _new_model(key):
    return dict(key=key, label=MODEL_REGISTRY[key]["label"], state="pending", tune=None, params=None,
                epoch=0, epochs=None, metrics=None, best_epoch=None,
                history={k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")})


def fold_events(events):
    plan, models, error_msg = {}, {}, None
    for e in events:
        kind, key = e.get("event"), e.get("model")
        if kind == "run_start":
            plan = {k: e.get(k) for k in ("tune", "device", "n_train", "n_val", "n_eval", "eval_split", "epochs", "trials")}
            models = {k: _new_model(k) for k in e["models"] if k in MODEL_REGISTRY}
        elif kind == "baselines_start":
            plan["phase"] = "baselines"
        elif kind == "run_done":
            plan["phase"] = "done"
        elif kind == "error":
            error_msg = e.get("message")
        elif key in models:
            m = models[key]
            if kind == "model_start":
                m["state"] = "training"
                plan["phase"] = "models"
            elif kind == "tune_start":
                m["state"] = "tuning"
                m["tune"] = dict(trial=0, of=e.get("trials"), best=None, results=[])
            elif kind == "tune_trial":
                m["tune"].update(trial=e["trial"], of=e["of"], best=e.get("best"))
                m["tune"]["results"].append(dict(state=e["state"], value=e.get("value")))
            elif kind == "tune_done":
                m["tune"]["best_params"] = e.get("best")
            elif kind == "train_start":
                m["state"], m["params"] = "training", e.get("params")
            elif kind == "epoch":
                m["epoch"], m["epochs"] = e["epoch"], e["epochs"]
                for k in m["history"]:
                    m["history"][k].append(e[k])
            elif kind == "plots_start":
                m["state"] = "plots"
            elif kind == "model_done":
                m.update(state="done", metrics=e.get("metrics"), best_epoch=e.get("best_epoch"))
    return plan, models, error_msg


def _tail(path, nbytes=16000):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            fh.seek(max(0, size - nbytes))
            text = fh.read().decode("utf-8", errors="replace")
        return text if size <= nbytes else text.split("\n", 1)[-1]
    except OSError:
        return ""


@app.post("/api/train/start")
def api_train_start():
    data = request.get_json(silent=True) or {}
    try:
        cmd = build_train_command(data)
        summary = dataset_summary(DATA_DIR, load_class_names(CLASSES_FILE))
        if summary["issues"]:
            raise ValueError("Dataset problem: " + summary["issues"][0])
        job.start(cmd, data)
    except (ValueError, RuntimeError) as exc:
        return error(str(exc), 409 if isinstance(exc, RuntimeError) else 400)
    return jsonify(ok=True, job_id=job.id)


@app.post("/api/train/stop")
def api_train_stop():
    return jsonify(stopped=job.stop())


@app.get("/api/train/status")
def api_train_status():
    state = job.state()
    if state == "idle":
        return jsonify(state="idle")
    plan, models, error_msg = fold_events(_read_events(job.dir / "progress.jsonl"))
    end = job.finished or time.time()
    return jsonify(state=state, job_id=job.id, elapsed=end - job.started, plan=plan, models=list(models.values()),
                   error=error_msg, returncode=job.proc.returncode if state != "running" else None,
                   log=_tail(job.dir / "log.txt"))


# ------------------------------------------------------------------ results
_WORDS = {"Cnn": "CNN", "Ml": "ML", "Pca": "PCA", "Tsne": "t-SNE", "Roc": "ROC", "Auc": "AUC",
          "2d": "2D", "3d": "3D", "Fp": "FP", "Fn": "FN"}


def _pretty(filename):
    stem = re.sub(r"^\d+_", "", os.path.splitext(filename)[0]).replace("_", " ").capitalize()
    return " ".join(_WORDS.get(w, w) for w in stem.split(" "))


def _plot_items(folder, url_prefix):
    if not folder.is_dir():
        return []
    return [dict(name=p.name, title=_pretty(p.name), url=f"{url_prefix}/{p.name}?v={int(p.stat().st_mtime)}")
            for p in sorted(folder.glob("*.png"))]


@app.get("/api/results")
def api_results():
    items = []
    for key in MODEL_REGISTRY:
        path = OUTPUTS_DIR / key / "metrics.json"
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        record["key"] = key
        record["plots"] = _plot_items(OUTPUTS_DIR / key / "plots", f"/outputs/{key}/plots")
        items.append(record)
    return jsonify(models=items, comparison=_plot_items(OUTPUTS_DIR / "comparison", "/outputs/comparison"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        print("Warning: this UI can start training jobs. Only expose it on a network you trust.")
    print(f"Tea grade UI: http://{args.host}:{args.port}  (device: {predictor.device})")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
