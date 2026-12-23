# Deepfake Detection with Grad-CAM

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)

Make deepfake detection easier to explore by comparing models and seeing which image regions influence their predictions.

| Input | Grad-CAM (earlier checkpoints) |
| --- | --- |
| <img src="docs/images/mark-zuckerberg-deepfake.webp" alt="Historical deepfake input" width="300"> | <img src="docs/images/mark-zuckerberg-deepfake-heatmap.png" alt="Grad-CAM overlay for the historical deepfake input" width="224"> |
| <img src="docs/images/donald-trump-real.jpg" alt="Historical real-image input" width="300"> | <img src="docs/images/donald-trump-real-heatmap.png" alt="Grad-CAM overlay for the historical real-image input" width="224"> |

## Try it

On Linux with Python 3.12, create an environment and install CPU PyTorch:

```bash
git clone https://github.com/thourihan/DeepfakeDetection.git
cd DeepfakeDetection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
deepfake-detection predict --image samples/real/neil_armstrong.jpg --device cpu --download-weights
```

Downloads EfficientFormerV2-S1 weights (~23.5 MB) if missing, prints JSON scores,
and saves a comparison PNG and metadata in `outputs/inference/`.

[More samples](samples/README.md) · [CUDA and installation options](docs/cli.md#installation)

## Compare models or open the UI

```bash
python -m pip install '.[models,ui]'
deepfake-detection predict --image samples/real/neil_armstrong.jpg samples/fake/stylegan_man.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu --download-weights
deepfake-detection ui --download-weights
```

Supports EfficientFormerV2-S1, EfficientNet-B3 and FasterViT-2-224.
The CLI and browser UI share the same inference service.

## Use it in Python

```python
from deepfake_detection import InferenceService

service = InferenceService.from_config(device="cpu", download_missing=True)
for result in service.predict_many(["samples/real/neil_armstrong.jpg"]):
    print(result.to_dict())
```

Reuse loaded models across images; access scores, heatmaps and overlays through
the [Python API](docs/inference-service.md).

## Go further

- [Commands and installation](docs/cli.md) · [Python API](docs/inference-service.md)
- [Configuration](docs/configuration.md) · [Checkpoints and downloads](docs/checkpoints.md)
- [Training and evaluation](docs/training.md) · [Research paper](docs/project-report.pdf)
- [Contributing and tests](CONTRIBUTING.md) · [Runtime architecture](docs/runtime.md) · [Compatibility guarantees](docs/compatibility-contract.md)

Found a bug or have an idea? [Open an issue](https://github.com/thourihan/DeepfakeDetection/issues).
