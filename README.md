# Deepfake Image Detection with Grad-CAM


![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Last Commit](https://img.shields.io/github/last-commit/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)
![Framework](https://img.shields.io/badge/framework-PyTorch-red.svg)

Run one or many image detectors and inspect the regions influencing their scores.
The Python service, image CLI, and browser UI share the same inference and
Grad-CAM implementation. EfficientFormerV2-S1 is the default; EfficientNet-B3 and
FasterViT are also available with released checkpoints. Training and labeled
dataset evaluation remain supported.

Use `deepfake-detection predict`, `evaluate`, `train`, and `weights`, or run
`python -m deepfake_detection`. See [command examples](docs/cli.md),
[configuration](docs/configuration.md), [checkpoints](docs/checkpoints.md), and
[training resume](docs/training.md).

## Quickstart: CPU inference without a dataset

Tested on Linux with Python 3.12. Run these commands from the repository root.
The headless install includes Grad-CAM and all three model builders; it does not
install Gradio, torchaudio, or CUDA runtime packages.

```bash
git clone https://github.com/thourihan/DeepfakeDetection.git
cd DeepfakeDetection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-inference.txt
deepfake-detection predict --image samples/real/neil_armstrong.jpg --device cpu --download-weights
```

The last command downloads the default released checkpoint (about 23.5 MB) only
if missing, then prints JSON scores and saves a Grad-CAM comparison PNG plus
metadata under `outputs/inference/`. No training or dataset download is required.
Model scores are softmax values, not calibrated guarantees of authenticity.

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it
with `.venv\Scripts\Activate.ps1` in PowerShell. The remaining Python commands
are the same. On macOS, install the PyTorch pair from the default package index
instead of using the CPU index URL. Windows/macOS installation has not been verified in CI. For a GPU,
install the matching PyTorch 2.9.0 / torchvision 0.24.0 wheels for your hardware
using the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)
before installing this project's requirements.

Try a synthetic face or compare models (install `.[models]` for EfficientNet/FasterViT):

```bash
deepfake-detection predict --image samples/fake/stylegan_man.jpg --device cpu
python -m pip install ".[models]"
deepfake-detection predict --image samples/real/neil_armstrong.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu --download-weights
```

The [samples folder](samples/README.md) has two photographs and two synthesized
faces with source credits and provenance labels. These examples demonstrate the
pipeline, not benchmark accuracy.

## Optional browser UI

```bash
python -m pip install -r requirements-ui.txt
deepfake-detection-ui --download-weights
```

Open the local URL printed in the terminal and upload one of the sample images.
The UI uses the same cached inference service as the CLI. Grad-CAM overlays show
the model's preprocessed image crop. User uploads are handled by the local app;
weights are fetched only when explicitly requested and missing.

## Features

- Cached single-model and multi-model inference through a reusable Python API.
- Class scores and optional Grad-CAM heatmaps and RGB overlays.
- CLI and UI adapters using the shared service.
- Opt-in release weight downloads with pinned size and checksum verification.
- Training and labeled evaluation with validation thresholds, metrics, and plots.

Research paper: [project report](461%20Final%20Project%20Paper.pdf).

## Sample Predictions and Heatmap Visualizations
These historical examples use earlier checkpoints. Scores vary with weights and
preprocessing; run the quickstart above for the current release's output.

### Deepfake Detection Example
**Mark Zuckerberg Deepfake**  
Predictions:  
EfficientNet: fake (62.11% confidence)  
FasterViT: fake (97.33% confidence)

<table>
  <tr>
    <td>
      <p><strong>Input Image</strong></p>
      <img src="docs/images/mark-zuckerberg-deepfake.webp" alt="Mark Zuckerberg Deepfake" width="361" height="224"/>
    </td>
    <td>
      <p><strong>Heatmap Visualization</strong></p>
      <img src="docs/images/mark-zuckerberg-deepfake-heatmap.png" alt="Heatmap of Mark Zuckerberg Deepfake" width="224" height="224"/>
    </td>
  </tr>
</table>

### Real Image Detection Example
**Donald Trump Real**  
Predictions:  
EfficientNet: real (97.83% confidence)  
FasterViT: real (98.55% confidence)

<table>
  <tr>
    <td>
      <p><strong>Input Image</strong></p>
      <img src="docs/images/donald-trump-real.jpg" alt="Donald Trump Real" width="301" height="224"/>
    </td>
    <td>
      <p><strong>Heatmap Visualization</strong></p>
      <img src="docs/images/donald-trump-real-heatmap.png" alt="Heatmap of Donald Trump Real" width="224" height="224"/>
    </td>
  </tr>
</table>

## Run inference on an image

After installing dependencies and downloading the configured release weights:

```bash
deepfake-detection predict --image docs/images/donald-trump-real.jpg
deepfake-detection predict --image docs/images/donald-trump-real.jpg --models efficientformerv2_s1 efficientnet_b3
```

Use the same cached inference service directly from Python:

```python
from deepfake_detection import InferenceService

service = InferenceService.from_config("config/predict.yaml")
result = service.predict("docs/images/donald-trump-real.jpg")
print(result.to_dict())
```

The service supports one or many models, model subsets, image streams, class
scores, and optional Grad-CAM. The web UI uses this same service. See the
[inference service guide](docs/inference-service.md) for result types, exports,
class labels, and examples without Gradio or a dataset.

## Installation profiles

- `requirements-inference.txt`: default-model inference, Grad-CAM and evaluation.
- `requirements-ui.txt`: the core runtime plus the current Gradio UI.
- `requirements.txt`: full runtime, including UI, all released model backends and training.
- `pip install ".[models]"`: add released EfficientNet/FasterViT backends.
- `pip install ".[train]"`: add training terminal output support.

Select CPU or CUDA PyTorch first as shown above. The requirements list direct
runtime dependencies rather than a platform-specific environment freeze.

The package source lives under `src/deepfake_detection/`; use
`python -m pip install -e '.[ui,models,train,test]'` for development. The wheel
contains the runtime, not example configs, samples, or datasets. When running
outside the checkout, pass `--config` with the path to your configuration.

## Training and evaluation

Image prediction and the UI share `InferenceService`. Training and labeled dataset evaluation are direct commands. Configuration examples live under `config/`:

- **`train.py`**: trains the models listed under `models:` in `config/train.yaml` (or a custom config).
- **`inference.py`**: predicts images with `--image`; without it, runs batch evaluation using `config/inference.yaml`, logging metrics, plots, and confusion matrices.
- **`web_ui.py`**: launches a browser-based Gradio UI for single-image inference and Grad-CAM overlays, using the same prediction settings and `selection` as the service.

### Commands

1. **Train models listed in `config/train.yaml`:**
   ```bash
   python -m pip install ".[train,models]"
   deepfake-detection train --config config/train.yaml
   ```

2. **Evaluate models defined in `config/inference.yaml`:**
   ```bash
   deepfake-detection evaluate --config config/inference.yaml
   ```

3. **Run the interactive web UI (Grad-CAM enabled):**
   ```bash
   deepfake-detection-ui --config config/predict.yaml
   ```
   - Honors the YAML’s `models` and `selection` so the UI stays in sync with CLI predictions.
   - Uses the per-model transforms and weight paths from the config (relative to the current working directory or absolute paths).
   - Exports CAM composites to `outputs/cam_exports/`.

Pass `--config` to any script to point at an alternate YAML while keeping the same structure.

### Inference checkpoints

Inference requires an explicit model `weights` file (legacy `inference.weights`) and rejects missing or
incompatible parameters. Both the CLI and UI use the same strict checkpoint loader.
Raw PyTorch state dictionaries and checkpoints containing `model` or `state_dict`
are supported. By default, missing files produce an error with the release download link. Add
`--download-weights` to the image CLI or UI to download missing compatible release
weights, or call `InferenceService.from_config(..., download_missing=True)`.
Custom architectures, class counts, and labels require your own trained weights.
Release downloads require the documented fake/real label mapping.

You can pre-download or verify the selected release weights without prediction:

```bash
python download_weights.py
python download_weights.py --models efficientformerv2_s1 efficientnet_b3
```

Downloads are verified before becoming visible at the configured path. Failed
or interrupted downloads leave no usable partial checkpoint. Existing files are
never replaced; the explicit downloader verifies them and reports a mismatch.
Normal inference continues to accept your existing custom trained checkpoints.
Labeled evaluation with `--download-weights` also skips existing checkpoints;
only the explicit `download_weights.py` command verifies existing release files.

The default inference selection is EfficientFormerV2-S1. For manual downloads, use the matching
[v0.3.0 release asset](https://github.com/thourihan/DeepfakeDetection/releases/tag/v0.3.0)
and save it using the configured local filename:

| Release asset | Local path |
| --- | --- |
| `efficientformerv2_s1_v0.3.0.pth` | `weights/efficientformerv2_s1.pth` |
| `efficientnet_b3_v0.3.0.pth` | `weights/efficientnet_b3.pth` |
| `faster_vit_2_224_v0.3.0.pth` | `weights/faster_vit_2_224.pth` |

Install `python -m pip install ".[models]"` to use the other released models;
add them to `selection` in `config/predict.yaml`.
RepViT remains available for training but has no v0.3.0 release checkpoint.
The released EfficientNet weights use `efficientnet_pytorch`, so their inference
architecture is `efficientnet_b3_legacy`. Newly trained `timm` EfficientNet weights
use `timm:efficientnet_b3` instead.
The shipped release inference configuration uses 224-pixel inputs.

See [runtime ownership](docs/runtime.md) and [configuration](docs/configuration.md)
for the implementation and legacy-input migration.

Each run directory contains `checkpoints/` (latest & best checkpoints), `logs/` (metrics), and `plots/` (confusion matrix and ROC curve when labels are available). The setup targets frame-level deepfake vs. real classification but works for multiclass `ImageFolder` datasets as well.

### Per-model transform toggles

Every transform in the training and evaluation pipelines can be toggled on or off per backbone. Add a `transforms:` block under each `models.<name>` entry in the YAML config and enable the transforms you need for training/inference for each model.
