# Commands

`deepfake-detection` is the single installed command; `python -m deepfake_detection`
uses the same parser. Run `deepfake-detection --help` or `<command> --help` for flags.
Help does not load PyTorch, model weights or the optional web stack.

```bash
deepfake-detection predict --image samples/real/neil_armstrong.jpg --device cpu --download-weights
deepfake-detection predict --image first.jpg second.jpg --models efficientformerv2_s1 efficientnet_b3 --no-cam
deepfake-detection weights --models efficientformerv2_s1 efficientnet_b3
deepfake-detection ui --download-weights
deepfake-detection evaluate --config config/inference.yaml --device cpu
deepfake-detection train --config config/train.yaml
deepfake-detection train --config config/train.yaml --models efficientnet_b3 --resume runs/model/run/checkpoints/latest.ckpt
```

## Installation

The README has the Linux CPU quick start. Install the PyTorch 2.9.0 / torchvision
0.24.0 wheels for your hardware before installing the project. For CUDA, use the
[PyTorch installation guide](https://pytorch.org/get-started/previous-versions/).
On macOS, use the default PyTorch index instead of the CPU index. On Windows,
create the environment with `py -3.12 -m venv .venv` and activate it with
`.venv\Scripts\Activate.ps1`. Linux/Python 3.12 is tested in CI; Windows and macOS
are not verified there.

From a checkout, choose the features you need:

| Install | Capabilities |
| --- | --- |
| `python -m pip install .` | Default-model inference, Grad-CAM and evaluation |
| `python -m pip install '.[models]'` | Additional released EfficientNet/FasterViT backends |
| `python -m pip install '.[ui]'` | Local inference studio |
| `python -m pip install '.[train,models]'` | Training with the models in the example training config |
| `python -m pip install -r requirements.txt` | All runtime features |

`pyproject.toml` owns dependency versions; `requirements.txt` selects the complete
runtime profile. Grad-CAM includes plotting and scoring dependencies in the core
profile. See [CONTRIBUTING.md](../CONTRIBUTING.md) for development and tests.

The installed package includes prediction defaults. Prediction, `weights` and `ui`
work outside a checkout; relative weights, images and output paths resolve against
the working directory. Use a Git checkout for samples, dataset configuration
examples, docs and the paper. Datasets and checkpoints are supplied separately.
`python -m deepfake_detection` runs the same CLI; see the
[migration table](#migrating-old-commands) for retired scripts.

## Prediction and weights

Prediction requires images and trained weights, never a dataset. Default settings
are loaded from the installed package, independent of the working directory.
`--config PATH` overrides them with YAML/JSON. Weights and export paths inside a
configuration remain cwd-relative. Initial loading is offline unless an explicit
`--download-weights` flag is supplied; the `weights` command explicitly prepares
and verifies official release files. Existing user checkpoints are preserved by
prediction/evaluation opt-in downloads.

Each prediction prints one JSON object on stdout with `source`, `predictions`,
`exports` and `effective_device`. Warnings go to stderr. CUDA falls back to CPU if
unavailable. `--no-cam` skips heatmaps; `--output-dir PATH` chooses export location.

## Local studio

```bash
python -m pip install '.[ui]'
deepfake-detection ui --download-weights
```

Open **http://127.0.0.1:8765**. Choose an image and one or more configured models,
then download the comparison PNG or JSON scores. Install `.[models,ui]` for the
additional released backends. No Node installation or frontend build is needed.

The **Video** tab takes an MP4, MOV or WebM (up to 100 MB and 60 seconds), runs the
selected [video detector](video.md) and shows a verdict with its confidence, the score
for every sampled frame against the cutoff, the highest-scoring frames, the detector's
known limits, and warnings for small, heavily compressed or borderline videos. Video
analysis needs no model configuration; it uses the built-in detectors.

The studio accepts JPEG/PNG/WebP images up to 10 MiB and 20 megapixels. Models load
on their first analysis and remain cached. `--download-weights` permits missing
release checkpoints to download on demand; without it, loading stays offline.
Image uploads and results are temporary in-memory data. A video is written to a
temporary file only while it is decoded and is deleted when the analysis ends.
Downloads go to the browser's chosen location; the studio does not write images or
exports into the server's working directory. The image CLI still writes to `outputs/inference/` by default.

`--config PATH` selects model definitions, default selection and device. Paths in
that file remain relative to the server's working directory. To bind another port
or a specific private-network address:

```bash
deepfake-detection ui --config /absolute/path/to/predict.yaml --port 9000
deepfake-detection ui --host 192.168.1.20 --port 8765
```

The bind address is automatically an accepted host. For all-interface binding,
supply the exact address clients will use:

```bash
deepfake-detection ui --host 0.0.0.0 --allowed-host 192.168.1.20
```

Repeat `--allowed-host NAME` for additional hostnames/IPs; it accepts neither URLs,
ports nor wildcard patterns. Use localhost or a trusted private network: this
release includes no authentication. Stop the server with Ctrl+C.

## Datasets

`train --recipe genvidbench-fast --data-root /absolute/path/to/data` prepares the
downloaded small video subset, trains MobileNetV4's cached-feature classifier and
reports held-out-generator video metrics. See [the recipe](fast-training.md) for
the pinned download command, exact splits and outputs. `--recipe` and `--config`
are alternative inputs; the other dataset commands below retain their behavior.

Dataset commands accept `--config`, `--models` and `--device`. In a checkout,
training defaults to `config/train.yaml` and evaluation to `config/inference.yaml`.
Outside a checkout, supply a dataset configuration explicitly; missing defaults
produce an actionable error. Evaluation supports `--download-weights`; training
supports `--resume PATH` for exactly one selected model. See [training.md](training.md)
for the complete-state and companion-best-checkpoint requirements.

## Migrating old commands

The following launchers are retired. Their operations are retained by the unified
CLI; old command spellings are intentionally no longer supported.

| Old invocation | Replacement |
| --- | --- |
| `python inference.py --image ...` | `deepfake-detection predict --image ...` |
| `python inference.py` | `deepfake-detection evaluate --config config/inference.yaml` |
| `python train.py` | `deepfake-detection train --config config/train.yaml` |
| `python download_weights.py` | `deepfake-detection weights` |
| `python web_ui.py` or `deepfake-detection-ui` | `deepfake-detection ui` |
| `python -m deepfake_detection.web_ui` | `python -m deepfake_detection ui` |

Remove `--config config/predict.yaml` to use bundled prediction defaults, or pass
a custom YAML file. The old headless/UI requirements files are retired: use
`pip install .`, `pip install '.[ui]'`, or the single `requirements.txt` instead.

The browser studio replaces Gradio in v0.4.0. The `ui` command and custom configuration
remain supported; the internal `deepfake_detection.web_ui` adapter is retired.
