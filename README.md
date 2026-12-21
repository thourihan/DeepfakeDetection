# Deepfake Image Detection with EfficientNet, FasterViT, and EfficientFormerV2

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Last Commit](https://img.shields.io/github/last-commit/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)
![Framework](https://img.shields.io/badge/framework-PyTorch-red.svg)

## Project Overview
This project detects deepfake images using modern CNN/ViT-family backbones. We use EfficientNet, FasterViT, and EfficientFormerV2-S1 to balance speed and accuracy, and to diversify architectures to reduce brittleness to dataset-specific artifacts. Models are integrated via `timm`, with reproducible training/evaluation and Grad-CAM visualizations.

Check out the research paper [here](https://docs.google.com/document/d/1Duh0sKFxBPB-_-t1U8HRtR3py7OVKb715McTbgyHh7Q/edit?usp=sharing)!

## Features
- **Multiple Backbones (via timm):** EfficientNet, FasterViT, and EfficientFormerV2-S1 for complementary accuracy/latency trade-offs.
- **Gradio Interface:** Simple web UI for uploading images and viewing model predictions.
- **Grad-CAM Visualization:** Heatmaps highlighting the regions driving model decisions (available across models).
- **Training & Evaluation Scripts:** Scripts for training and evaluation with Grad-CAM outputs. 

## Sample Predictions and Heatmap Visualizations
Here are a couple of examples of the model's output, along with heatmap visualizations for each.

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
python inference.py --image docs/images/donald-trump-real.jpg
python inference.py --image docs/images/donald-trump-real.jpg --models efficientformerv2_s1 efficientnet_b3
```

Use the same cached inference service directly from Python:

```python
from deepfake_detection import InferenceService

service = InferenceService.from_config("config/inference.yaml")
result = service.predict("docs/images/donald-trump-real.jpg")
print(result.to_dict())
```

The service supports one or many models, model subsets, image streams, class
scores, and optional Grad-CAM. The web UI uses this same service. See the
[inference service guide](docs/inference-service.md) for result types, exports,
class labels, and examples without Gradio or a dataset.

## Installation
To set up the project, follow these steps:
1. **Clone the repository.**
2. **Install dependencies:** We use Python 3.12+  
   Install with:
   ```bash
   pip install -r requirements.txt
   ```

## Orchestrating runs (training & inference)

Image prediction and the UI share `InferenceService`. Training and labeled dataset evaluation use the orchestrator. All three entrypoints read YAML configs under `config/`:

- **`train.py`**: trains the models listed under `models:` in `config/train.yaml` (or a custom config).
- **`inference.py`**: predicts images with `--image`; without it, runs batch evaluation using `config/inference.yaml`, logging metrics, plots, and confusion matrices.
- **`web_ui.py`**: launches a browser-based Gradio UI for single-image inference and Grad-CAM overlays, using the same config and `selection` as the orchestrator.

### Commands

1. **Train models listed in `config/train.yaml`:**
   ```bash
   python train.py
   ```

2. **Evaluate models defined in `config/inference.yaml`:**
   ```bash
   python inference.py
   ```

3. **Run the interactive web UI (Grad-CAM enabled):**
   ```bash
   python web_ui.py --config config/inference.yaml
   ```
   - Honors the YAML’s `models` and `selection` so the UI stays in sync with orchestrator runs.
   - Uses the per-model transforms and weight paths from the config (relative to the current working directory or absolute paths).
   - Exports CAM composites to `outputs/cam_exports/`.

Pass `--config` to any script to point at an alternate YAML while keeping the same structure.

### Inference checkpoints

Inference requires an explicit `inference.weights` file and rejects missing or
incompatible parameters. Both the CLI and UI use the same strict checkpoint loader.
Raw PyTorch state dictionaries and checkpoints containing `model` or `state_dict`
are supported. Missing files produce an error with the release download link.

The default inference selection is EfficientFormerV2-S1. Download the matching
[v0.3.0 release asset](https://github.com/thourihan/DeepfakeDetection/releases/tag/v0.3.0)
and save it using the configured local filename:

| Release asset | Local path |
| --- | --- |
| `efficientformerv2_s1_v0.3.0.pth` | `weights/efficientformerv2_s1.pth` |
| `efficientnet_b3_v0.3.0.pth` | `weights/efficientnet_b3.pth` |
| `faster_vit_2_224_v0.3.0.pth` | `weights/faster_vit_2_224.pth` |

The other released models can be added to `selection` in `config/inference.yaml`.
RepViT remains available for training but has no v0.3.0 release checkpoint.
The released EfficientNet weights use `efficientnet_pytorch`, so their inference
entry uses `build_released_efficientnet`. Newly trained `timm` EfficientNet weights
need an inference model entry with `kind: timm` and `id: efficientnet_b3` instead.
The shipped release inference configuration uses 224-pixel inputs.

See [development status](docs/development-status.md) for the remaining merge gates
on the shared-engine refactor.

Each run directory contains `checkpoints/` (latest & best checkpoints), `logs/` (console outputs), and `plots/` (confusion matrix and ROC curve when labels are available). The setup targets frame-level deepfake vs. real classification but works for multiclass `ImageFolder` datasets as well.

### Per-model transform toggles

Every transform in the training and evaluation pipelines can be toggled on or off per backbone. Add a `transforms:` block under each `models.<name>` entry in the YAML config and enable the transforms you need for training/inference for each model.
