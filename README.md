# Deepfake Detection with Grad-CAM

[![CI](https://github.com/thourihan/DeepfakeDetection/actions/workflows/ci.yml/badge.svg)](https://github.com/thourihan/DeepfakeDetection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)

Check whether a face image is fake and see where the model looked. Lightweight classifiers run on your own machine, from the command line, a browser studio or Python. It can also check whether a video is AI-generated.

[![Local inference studio with model scores and Grad-CAM comparisons](docs/images/studio.png)](docs/cli.md#local-studio)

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

## Check a video

```bash
deepfake-detection predict-video clip.mp4 --device cpu
```

For fully AI-generated clips, not face swaps. It misses many fakes, so read
[how accurate it is](docs/video.md) before relying on a "real" verdict.
The first run downloads CLIP weights.

## Compare models or open the UI

```bash
python -m pip install '.[models,ui]'
deepfake-detection predict --image samples/real/neil_armstrong.jpg samples/fake/stylegan_man.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu --download-weights
deepfake-detection ui --download-weights
```

Supports EfficientFormerV2-S1, EfficientNet-B3 and FasterViT-2-224.
The CLI and browser UI share the same inference service.
Open **http://127.0.0.1:8765** after launching the UI.
The **Video** tab does the same for an MP4, with a frame-by-frame timeline.

## Use it in Python

```python
from deepfake_detection import InferenceService

service = InferenceService.from_config(device="cpu", download_missing=True)
for result in service.predict_many(["samples/real/neil_armstrong.jpg"]):
    print(result.to_dict())
```

Reuse loaded models across images; access scores, heatmaps and overlays through
the [Python API](docs/inference-service.md).

## Documentation

- **Use:** [commands and installation](docs/cli.md) · [Python API](docs/inference-service.md) · [video detection](docs/video.md) · [checkpoints](docs/checkpoints.md)
- **Train:** [training](docs/training.md) · [configuration](docs/configuration.md) · [fast video training](docs/fast-training.md)
- **Contribute:** [setup and tests](CONTRIBUTING.md) · [runtime architecture](docs/runtime.md) · [compatibility guarantees](docs/compatibility-contract.md)
- **Background:** [original project report](docs/project-report.pdf) · [v0.5.0 release notes](docs/releases/v0.5.0.md)

Started as a college machine learning project by Henry Gutierrez, Devin Hunsberger and
Tim Hourihan. [MIT license](LICENSE).

Found a bug or have an idea? [Open an issue](https://github.com/thourihan/DeepfakeDetection/issues).
