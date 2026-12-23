# Deepfake Image Detection with Grad-CAM

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![License](https://img.shields.io/github/license/thourihan/DeepfakeDetection.svg)
![GitHub release](https://img.shields.io/github/v/release/thourihan/DeepfakeDetection.svg)
![Stars](https://img.shields.io/github/stars/thourihan/DeepfakeDetection?style=social)

Run one or many image detectors and inspect the regions influencing their scores.
The Python API, command line and browser UI share cached inference and Grad-CAM.
EfficientFormerV2-S1 is the default; released EfficientNet-B3 and FasterViT models,
training, and labeled dataset evaluation are also supported.

## Quickstart

Tested on Linux with Python 3.12. From a checkout, install CPU PyTorch first:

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

This downloads the default checkpoint (about 23.5 MB) only if missing, prints JSON
scores, and exports a comparison PNG and metadata to `outputs/inference/`.
No dataset or training is required. Scores are softmax values, not calibrated
guarantees of authenticity. The [credited samples](samples/README.md) demonstrate
the pipeline, not benchmark accuracy.

On Windows, use `py -3.12 -m venv .venv` and activate with
`.venv\Scripts\Activate.ps1`. On macOS, install the PyTorch pair from the default
index instead of the CPU index. Windows/macOS are not verified in CI. For CUDA,
choose matching wheels from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)
before installing this project.

## One command, five operations

```bash
deepfake-detection predict --image samples/real/neil_armstrong.jpg samples/fake/stylegan_man.jpg --device cpu
deepfake-detection weights
deepfake-detection ui --download-weights
deepfake-detection evaluate --config config/inference.yaml --device cpu
deepfake-detection train --config config/train.yaml
```

Install the relevant extras before using optional features:

| Install | Capabilities |
| --- | --- |
| `python -m pip install .` | Default-model inference, Grad-CAM and evaluation |
| `python -m pip install '.[models]'` | Additional released EfficientNet/FasterViT backends |
| `python -m pip install '.[ui]'` | Gradio browser interface |
| `python -m pip install '.[train,models]'` | Training with the models in the example training config |
| `python -m pip install -r requirements.txt` | All runtime features, including UI, extra models and training |

`pyproject.toml` owns dependency versions; `requirements.txt` selects the complete
profile. Gradio, extra model backends and training output support are optional.
Grad-CAM's dependencies include plotting and scoring libraries even in the core
profile. Development setup is in [CONTRIBUTING.md](CONTRIBUTING.md).

After installing the extra model backends, compare releases:

```bash
deepfake-detection predict --image samples/real/neil_armstrong.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu --download-weights
```

The UI opens a local browser interface and uses the same service as the CLI.
Uploads are handled by the local app. `ui --help` works without loading Gradio.
Evaluation/training require an ImageFolder dataset and a configuration pointing
to it; the example dataset path is not downloaded or created automatically.

## Python API

```python
from deepfake_detection import InferenceService

service = InferenceService.from_config(device="cpu")
result = service.predict("samples/real/neil_armstrong.jpg")
print(result.to_dict())

for result in service.predict_many(["samples/real/neil_armstrong.jpg"], gradcam=False):
    print(result.to_dict())
```

Model loading is offline unless `download_missing=True` is explicitly requested.
The installed package includes prediction defaults, so prediction, `weights` and
`ui` work outside a checkout. Weight and output paths remain relative to the
working directory; pass absolute image/config paths when appropriate. Use
`--config my-detectors.yaml` or `from_config(path)` to override the defaults.

The source is under `src/deepfake_detection/`. Wheels and source archives contain the runtime and its
small default configuration. Use a Git checkout for the full examples, samples,
docs and paper; datasets and weights are supplied separately.
`python -m deepfake_detection` runs the same CLI. See the
[command migration table](docs/cli.md#migrating-old-commands) for retired scripts.

## Guides

- [Commands and migration](docs/cli.md)
- [Python service and result objects](docs/inference-service.md)
- [Configuration, labels and architecture identities](docs/configuration.md)
- [Checkpoints and release downloads](docs/checkpoints.md)
- [Training and explicit resume](docs/training.md)
- [Runtime ownership](docs/runtime.md)
- [Research paper](docs/project-report.pdf)

## Historical visualizations

These examples use earlier checkpoints. Run the quickstart for current outputs.
Overlays show the model's preprocessed crop and illustrate influential regions;
they do not establish authenticity or benchmark accuracy.

| Input | Grad-CAM |
| --- | --- |
| <img src="docs/images/mark-zuckerberg-deepfake.webp" alt="Historical deepfake example" width="300"> | <img src="docs/images/mark-zuckerberg-deepfake-heatmap.png" alt="Historical deepfake heatmap" width="224"> |
| <img src="docs/images/donald-trump-real.jpg" alt="Historical real-image example" width="300"> | <img src="docs/images/donald-trump-real-heatmap.png" alt="Historical real-image heatmap" width="224"> |
