"""Shared configuration: paths, model registry, defaults, grade descriptions."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
CLASSES_FILE = BASE_DIR / "classes.txt"

# Weights are saved as <model_key>_<TASK>.pth, the same naming convention as the
# existing app.py (resnet18_tea_region.pth -> resnet18_tea_grade.pth), and each
# one is a plain state_dict, so app.py's load_model() can load them unchanged.
TASK = "tea_grade"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_REGISTRY = {
    "shufflenetv2":   {"label": "ShuffleNetV2",    "builder": "shufflenet_v2_x1_0", "weights": "ShuffleNet_V2_X1_0_Weights"},
    "efficientnetb0": {"label": "EfficientNet-B0", "builder": "efficientnet_b0",    "weights": "EfficientNet_B0_Weights"},
    "mobilenetv2":    {"label": "MobileNetV2",     "builder": "mobilenet_v2",       "weights": "MobileNet_V2_Weights"},
    "squeezenet":     {"label": "SqueezeNet",      "builder": "squeezenet1_0",      "weights": "SqueezeNet1_0_Weights"},
    "resnet18":       {"label": "ResNet18",        "builder": "resnet18",           "weights": "ResNet18_Weights"},
}
MODEL_KEYS = list(MODEL_REGISTRY)

# Defaults shared by train.py (argparse) and the training UI.
DEFAULTS = dict(
    epochs=50,
    patience=7,            # early stopping patience (epochs without improvement)
    min_delta=1e-3,        # smallest val-loss drop that counts as improvement
    monitor="val_loss",    # "val_loss" or "val_acc"
    batch_size=32,
    lr=1e-4,
    weight_decay=1e-4,
    optimizer="adamw",     # adam | adamw | sgd
    dropout=0.2,
    label_smoothing=0.05,
    color_jitter=0.1,      # 0 disables; colour is the main grading cue, so keep it mild
    img_size=224,
    seed=42,
    dpi=300,
    trials=12,
    trial_epochs=8,
)

GRADE_INFO = {
    "OP":   {"name": "Orange Pekoe",
             "note": "Long, wiry whole-leaf grade."},
    "BOP":  {"name": "Broken Orange Pekoe",
             "note": "Leaf broken into smaller pieces than OP."},
    "BOPF": {"name": "Broken Orange Pekoe Fannings",
             "note": "Finer particles than BOP."},
}
