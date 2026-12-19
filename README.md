# Tea grade classification (BOP, BOPF, OP)

Trains five CNNs on tea liquor images, tunes and compares them, and gives you a web UI to
train models and to test real liquor photos.

```
tea_grade_system/
  classes.txt            BOP, BOPF, OP  (this file decides the class order)
  train.py               command-line training: early stopping, tuning, graphs
  grade_app.py           web UI: test a photo, train models, browse results
  split_dataset.py       optional: split one folder of images into train/val/test
  static/index.html      the UI page
  tea_grade/             data loading, models, training loop, tuning, plots, inference
  data/                  your images (you create this, see below)
  models/                trained weights, created by training
  outputs/               metrics and graphs per model, created by training
```

## 1. Set up

Use a **new folder**, not the folder that holds your existing `app.py`. Your current
`classes.txt` lists the seven regions and your existing app reads it, so the two projects
must not share one.

```
pip install -r requirements.txt
```

Training is much faster on an NVIDIA GPU (install the CUDA build of PyTorch from pytorch.org).
It also runs on CPU. The first run downloads the ImageNet starting weights, so it needs internet once.

## 2. Prepare the images

Option A: put your photos in one folder per grade and let the script split them.

```
raw/BOP/*.jpg   raw/BOPF/*.jpg   raw/OP/*.jpg
python split_dataset.py raw --max-side 512
```

`--max-side 512` shrinks big phone photos once, which makes every training epoch much faster.
The split is 70 / 15 / 15 per grade and reproducible.

Option B: build it yourself. Folder names must match `classes.txt` exactly.

```
data/train/BOP  data/train/BOPF  data/train/OP
data/val/BOP    data/val/BOPF    data/val/OP
data/test/...   (optional, strongly recommended)
```

Training images should be cropped the same way as the photos you will test with. The UI's
"Raw photo" mode reuses the cup-detection and crop pipeline from your `app.py`.

## 3. Train

```
python train.py                                   # all five models
python train.py --models resnet18,mobilenetv2     # some of them
python train.py --tune --trials 15                # tune hyper-parameters first, then train
python train.py --models efficientnetb0 --epochs 80 --patience 10 --dpi 400
python train.py --help
```

Models: `shufflenetv2`, `efficientnetb0`, `mobilenetv2`, `squeezenet`, `resnet18`.

**Early stopping.** Training stops when validation loss has not improved by `--min-delta` for
`--patience` epochs (default 7; the original used 2, which stops on ordinary noise). The best epoch's
weights are restored and saved. `--monitor val_acc` stops on accuracy instead. The learning rate is
also halved when validation loss stalls.

**Tuning (`--tune`).** Optuna searches, per model: optimizer (Adam, AdamW, SGD), learning rate,
weight decay, batch size, dropout, label smoothing and colour jitter. Each trial trains for at most
`--trial-epochs` epochs (default 8) and is scored by its best validation loss. Poor trials are
pruned after a few epochs. The best settings are then used for the full training run and are saved
in `outputs/<model>/tuning.json`. Cost is roughly `--trials` x `--trial-epochs` extra epochs per model,
so start small (`--trials 8`) on CPU.

**Efficiency.** Mixed precision on GPU, no per-step GPU sync, parallel data loading, one pass that
produces predictions and features together, SVM/RF baselines computed once and cached,
and early stopping. Pre-shrinking images with `split_dataset.py --max-side` is the biggest win on large photos.

## 4. Graphs

Every model gets about 20 graphs in `outputs/<model>/plots/`, saved as PNG at 14 x 9 inches and
300 dpi (roughly 3500 x 2400 pixels after margins are trimmed; the original were 6.4 x 4.8 inches at 100 dpi). Change the
resolution with `--dpi`. They cover the confusion matrix (counts and normalised), accuracy and loss
curves, per-class radar, ROC and precision-recall curves, AUC per class, false positives and
negatives, confidence by grade, PCA 2D/3D, t-SNE, the classification report, tuning progress and
parameter importance, and CNN versus SVM and random forest. `outputs/comparison/` compares all
trained models: metrics, accuracy against speed, model size and training time, plus `summary.csv`.

## 5. The web UI

```
python grade_app.py        # open http://127.0.0.1:5000
```

* **Test a sample**: drop a liquor photo, choose a model, get the grade, confidence, the probability
  of each grade, and the average liquor colour. "Raw photo" finds and crops the cup (the detected
  ring is drawn on your photo); "Already cropped" uses the image as is. Tick *Also run every trained
  model* to see all five side by side with an averaged ensemble result.
* **Train models**: pick models and settings, optionally turn on tuning, press Start. Progress,
  live loss and accuracy charts and the log update while it runs; Stop ends the job and keeps
  models that already finished. Training runs as a separate process, so you can refresh the page.
* **Results**: metrics table, per-model graph gallery (click to enlarge) and the model comparison.

The UI binds to `127.0.0.1` because it can start training jobs. Use `--host 0.0.0.0` only on a network you trust.

## 6. What changed from the original script

* Metrics and graphs now use the **best** epoch's weights (the original used whatever the last epoch left behind).
* Early stopping and checkpointing watch the same metric (the original saved on accuracy but stopped on loss).
* Class order comes from `classes.txt`, and folder names are checked against it, so a label can never silently map to the wrong name.
* The epoch-time graph shows **measured** times (it was random numbers).
* SVM / random-forest features no longer come from augmented images, and the PCA/t-SNE plots show the trained model's own features (they were ImageNet ResNet18 features under a ShuffleNetV2 title).
* The confidence boxplot uses softmax probabilities on validation images (it used raw logits on the training set).
* Fixed a crash when the last training batch has a single image, removed the deprecated `pretrained=True`, and removed emoji output that fails on Windows consoles.
* Imbalanced grades are handled with class-weighted loss (turn off with `--no-class-weights`).
* Vertical flips are added to augmentation, and colour jitter is mild by default and tunable, because liquor colour is a main cue.

## 7. Notes

* **Without `data/test`** the final report uses the validation images, which also drive early stopping and tuning, so the numbers are slightly optimistic. Add a test split for an honest estimate.
* **Not a tea detector.** A photo of something else will still get a grade (the UI shows a low-confidence note when probabilities are flat). Your existing `utils.is_tea_liquor_image` can be called in `grade_app.py`'s `api_predict` if you want to reject non-tea images.
* **Using these models in your existing `app.py`.** The weights are `<model>_tea_grade.pth`, the same naming and head layout as your `*_tea_region.pth` files, so `load_model(...)` works with a 3-class head. Do not just replace `classes.txt` there: the region probability vector feeds your polyphenol model. Load the grade models as separate models with their own class list.
* On Windows, if data loading complains about worker processes, add `--workers 0`.
"# Tea_Grade_System" 
