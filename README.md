# Thin2Seg

**Single-cell segmentation of label-free FLIM at low photon counts,.**

Thin2Seg adapts [Cellpose-SAM](https://github.com/MouseLand/cellpose) to short, photon-starved acquisitions.
It uses **one annotated image** and some unannotated recordings. No denoising step is required.

[![Thin2Seg slideshow: click to open the animated presentation](visuals/preview.jpg)](https://guangchenw.github.io/Thin2Seg/visuals/slideshow.html)

<p align="center"><a href="https://guangchenw.github.io/Thin2Seg/visuals/slideshow.html"><b>▶ Open the animated slideshow</b></a>
(may take some time to load; use the arrow keys to step through it)</p>

## How it works

1. **Photon thinning.** Each detected photon of a full recording is kept independently with probability *p*.
  The result is a *p*-fold shorter acquisition and stays pixel-aligned with the original (`thin2seg/data/thinning.py`).
2. **Full-photon feature target.** The network sees the thinned copy. It learns to predict the features that
  an exponential moving average (EMA) of itself extracts from the full recording.
  (`thin2seg/train/trainer.py`, `thin2seg/model/features.py`).
3. **Plain Cellpose-SAM model at inference.** The trained model is applied directly to photon counts.
4. **Label-free quality control (optional).** A per-cell certificate checks whether a low-photon mask agrees
  with what a full acquisition would give. It is calibrated on unannotated recordings and selects cells at
  a chosen false-discovery rate (`thin2seg/qc/`). Note that this process requires additional images.


## Installation

Python 3.11 with [Pipenv](https://pipenv.pypa.io). From the repository root, run:

```
pipenv install
pipenv shell
```

The `Pipfile` installs PyTorch from the CUDA 13.0 wheel index. For another CUDA version or a CPU
build, edit the `pytorch` source URL in `Pipfile` before installing. Cellpose will download the
Cellpose-SAM weights (`cpsam_v2`) on first use.

Hardware: training a model takes about 30 minutes on a 12 GB GPU. Inference fits in 4 GB. You
can add `device: cpu` at the top level of a config to run on the CPU. Training on the CPU
can be very slow, but useful for testing a setup.

## Data

A FLIM recording is used in the form of photons per pixel summed over the delay-time bins (`thin2seg/data/io.py`).

| file | read as |
|---|---|
| `.ptu` (PicoQuant TTTR) | Ensure the correct `channel` is specified |
| `.tif`, `.tiff`, `.npy` | photon counts, `[Y, X]`, or `[H, Y, X]` with the delay-time (or frame) axis first |

Counts must be raw integers. **Scaled, normalised or denoised images cannot be used**.

Recordings are listed in CSV manifests. Paths are relative to the directory you run the command
from. Each recording is referred to by the stem of its file name, which must be unique.

Annotated recordings (one is enough to train, but more can improve results):

```
image_path,channel,instance_map_path
data/my_dataset/img_01.ptu,0,data/my_dataset/img_01_cells.tif
```

Unannotated recordings:

```
image_path,channel
data/my_dataset/img_07.ptu,0
```

`instance_map_path` is a label TIFF (0 = background, one integer per cell). `channel` is
0-based and may be omitted (defaults to 0).

## Usage

Every task runs from a YAML config:

```
python -m thin2seg --config my_config.yaml
```

A config names its `task`, holds a section with that task's settings, and shares the common
sections below (`thin2seg/config.py`):

```yaml
task: train                        # see the task list below
# device: cpu                      # auto (default), cuda or cpu
data:
  labeled_csv: data/my_dataset/labeled.csv
  pool_csv: data/my_dataset/pool_train.csv
  counts_dir: cache/my_dataset/counts          # optional cache of decoded count images
  reference_csv: data/my_dataset/photon_reference.csv
  budget_mode: absolute            # or ratio
cellpose:
  pretrained_model: cpsam_v2
  eval: {flow_threshold: 0.8, cellprob_threshold: 0.0, min_size: 15}
```

### Tasks

| `task` | module | purpose |
|---|---|---|
| `split_pool` | `thin2seg/data/split.py` | split the unannotated pool into a training half and a calibration half |
| `photon_reference` | `thin2seg/data/reference.py` | median photons per cell pixel of every recording, the unit of absolute budgets |
| `train` | `thin2seg/train/run.py` | train Thin2Seg (and its variants or fine-tuning baselines), then evaluate on the held-out annotated images |
| `evaluate` | `thin2seg/eval/evaluate.py` | F1 across photon budgets for any Cellpose-SAM weights |
| `predict` | `thin2seg/predict.py` | masks (and optional overlays) for new recordings |
| `error_budget` | `thin2seg/eval/error_budget.py` | split a model's error into model error and photon-induced error |
| `certify` | `thin2seg/qc/certify.py` | calibrate once, then certify the masks of new short acquisitions |

The docstring of each module documents its config section and output files in full.

### Typical workflow

**0. Split the pool.** If you plan on doing certification,
it must be calibrated on recordings the model has not trained on; if not, set `train_fraction` to 1.0.

```yaml
task: split_pool
split_pool:
  pool_csv: data/my_dataset/unlabeled.csv
  train_csv: data/my_dataset/pool_train.csv
  calibration_csv: data/my_dataset/pool_calibration.csv
  train_fraction: 0.5
  seed: 0
```

**1. Measure photon levels.** Writes the table that `data.reference_csv` points to.

```yaml
task: photon_reference
photon_reference:
  out: data/my_dataset/photon_reference.csv
  ckpt: cpsam_v2
```

**2. Train.** Use the common sections shown above, with `pool_csv` set to the training half.

```yaml
task: train
train:
  out_dir: runs/my_dataset
  train_budgets: [full, 8, 4, 2, 1, 0.5]   # every training image is used at each budget
  eval_budgets: [full, 2, 1, 0.5]
  eval_draws: 3
  folds:
    A: {train: [img_01]}                   # stem(s) of the annotated image(s) to train on
  variants:
    - {name: thin2seg, feature_target: ema, labeled_repeat: balanced}
```

The weights are written to `<out_dir>/thin2seg/foldA/thin2seg_foldA`. They form an ordinary
Cellpose-SAM model: pass the path as `ckpt` to the other tasks. Finished variants are skipped,
so you can restart an interrupted run. Set `evaluate: false` to train without held-out images.

**3. Segment new recordings.**

```yaml
task: predict
predict:
  ckpt: runs/my_dataset/thin2seg/foldA/thin2seg_foldA
  images_csv: data/my_dataset/short_acquisitions.csv
  out_dir: runs/my_dataset/predictions
  overlays: true
```

**4. Certify masks (optional).** First calibrate on the held-back half of the pool:

```yaml
task: certify
certify:
  mode: calibrate
  ckpt: runs/my_dataset/thin2seg/foldA/thin2seg_foldA
  out_dir: runs/my_dataset/certify
  pool_csv: data/my_dataset/pool_calibration.csv
  budgets: [2, 1, 0.5]           # photon levels the short acquisitions will have
  tau: 0.5                       # IoU at which a mask counts as unchanged
  score: learned                 # learned | flow | cellprob
```

Then certify new acquisitions at a false-discovery rate `alpha`:

```yaml
task: certify
certify:
  mode: apply
  ckpt: runs/my_dataset/thin2seg/foldA/thin2seg_foldA
  calibrator: runs/my_dataset/certify/calibrator.npz
  images_csv: data/my_dataset/short_acquisitions.csv
  out_dir: runs/my_dataset/certified
  alpha: 0.1
```

For each acquisition this writes `<name>_masks.tif` (all candidate cells),
`<name>_certified.tif` (certified cells only) and `<name>_cells.csv` (score, p-value and
decision for each cell).

### Using a trained model from Python

```python
from thin2seg.data.io import read_counts
from thin2seg.model.cellpose import load_model, network_input

model = load_model("runs/my_dataset/thin2seg/foldA/thin2seg_foldA")
counts = read_counts("data/my_dataset/short_acquisition.ptu")
masks, flows, _ = model.eval(network_input(counts), channel_axis=0, normalize=False,
                             flow_threshold=0.8)
```

`network_input` applies the same scaling used in training: the 1st to 99th percentile of the
counts. The scaling is scale-free, so a short acquisition needs no rescaling.

### Photon budgets

By default budgets are given in **median photons per cell pixel** (ppp). Every image is then
thinned to the same signal level, however bright it was. An image already dimmer than a budget is
used at full photons for that budget. With `data.budget_mode: ratio`, budgets are instead
fractions of each recording, e.g. `[full, 0.25, 0.1]` (`thin2seg/data/budget.py`).

Every thinned copy is seeded by the image name and the budget. Every run and every model
therefore sees the same evaluation inputs.

## Training variants

`task: train` can also train the baselines and ablations, each set by its `variants` entry
(see `thin2seg/train/run.py`):

| variant settings | model |
|---|---|
| `feature_target: null`, `train_budgets: [full]` | fine-tuned Cellpose-SAM |
| `feature_target: null` | photon augmentation (thinned copies, segmentation loss only) |
| `feature_target: ema` | **Thin2Seg** |
| `feature_target: frozen`, `teacher: <variant>` | Thin2Seg with a frozen teacher instead of the EMA |
| `pseudo_labels: true`, `teacher: <variant>` | adds the teacher's filtered full-photon masks as labels for the pool |
| `noise_model: gaussian` / `gaussian_hetero` | Gaussian noise instead of photon thinning |

## Method overview

Let $X_b$ be a thinned copy of recording $X$, $h_\theta$ the network features (the neck of the
Cellpose-SAM encoder), $q_\phi$ the predictor and $\bar\theta$ the EMA parameters. The loss is

$$\mathcal{L} = \mathcal{L}_\mathrm{seg} + \lambda(t)\,\big[2 - 2\cos\big(q_\phi(h_\theta(X_b);\, b, b_X),\ \mathrm{sg}\, h_{\bar\theta}(X)\big)\big] + w_\mathrm{var}\,\mathcal{L}_\mathrm{var}$$

* $\mathcal{L}_\mathrm{seg}$: the Cellpose flow and cell-probability loss, on annotated pixels only.
* $q_\phi$: a per-token MLP conditioned on the photon levels of the thinned copy and of the full
  recording.
* $\mathcal{L}_\mathrm{var}$: a floor on the per-channel spread of the features, which prevents
  collapse.
* $\lambda(t)$ rises linearly from 0 to 1 between epochs 10 and 20. The EMA momentum rises from
  0.99 to 0.999. These and the other settings of the feature term can be changed in the `feature:`
  section of a training config (`thin2seg/train/trainer.py`).

## Citation

> G. Wang, M. Nosè, H. Zhou, R. I. Dmitriev, M. G. Monaghan, M. Zhang.
> *Thin2Seg: Single-cell Segmentation of Label-free FLIM at Low Photon Counts.* (under review)

## License

MIT (see `LICENSE`). The Cellpose-SAM weights are subject to their own license.
