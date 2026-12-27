# Deepfake Detection with Grad-CAM

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)

Check whether a video or image is a deepfake, see how confident the model is, and compare how detectors hold up on generators they were not trained on. Video detection and the evaluation protocol are where the project is heading; still-image detection with Grad-CAM stays fully supported.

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
python -m pip install .
deepfake-detection predict-video clip.mp4 --device cpu
```

Prints a verdict (`fake` or `real`), the probability, the per-frame scores and their
timestamps.

**How it works:** the clip is re-encoded in one standard way, so file format gives little away.
Eight frames go through a frozen CLIP ViT-B/16, a ~10 KB classifier trained here scores each
one, and the scores are averaged.

**How well:** on [GenBuster-Bench++](https://huggingface.co/datasets/l8cv/GenBuster-Bench-plusplus)
(1,000 real and 1,000 AI-generated clips, none used to build the detector) it scores 0.91 AUC.
At its default cutoff it catches 55% of the fakes and wrongly flags 5% of real clips, so
"real" is not proof that a clip is real. These are fully AI-generated videos, not face swaps.
[Full results and limits](docs/video.md).

## Compare models or open the UI

```bash
python -m pip install '.[models,ui]'
deepfake-detection predict --image samples/real/neil_armstrong.jpg samples/fake/stylegan_man.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu --download-weights
deepfake-detection ui --download-weights
```

Supports EfficientFormerV2-S1, EfficientNet-B3 and FasterViT-2-224.
The CLI and browser UI share the same inference service.
Open **http://127.0.0.1:8765** after launching the UI.
The **Video** tab takes an MP4, shows a verdict with its confidence and a frame-by-frame timeline.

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
- [Video detection](docs/video.md) · [Fast video training](docs/fast-training.md)
- [Training and evaluation](docs/training.md) · [Research paper](docs/project-report.pdf) · [v0.5.0 release notes](docs/releases/v0.5.0.md)
- [Contributing and tests](CONTRIBUTING.md) · [Runtime architecture](docs/runtime.md) · [Compatibility guarantees](docs/compatibility-contract.md)

Found a bug or have an idea? [Open an issue](https://github.com/thourihan/DeepfakeDetection/issues).
