# Commands

`deepfake-detection` is the single installed command; `python -m deepfake_detection`
uses the same parser. Run `deepfake-detection --help` or `<command> --help` for flags.
Help does not load PyTorch, model weights or Gradio.

```bash
deepfake-detection predict --image samples/real/neil_armstrong.jpg --device cpu --download-weights
deepfake-detection predict --image first.jpg second.jpg --models efficientformerv2_s1 efficientnet_b3 --no-cam
deepfake-detection weights --models efficientformerv2_s1 efficientnet_b3
deepfake-detection ui --download-weights
deepfake-detection evaluate --config config/inference.yaml --device cpu
deepfake-detection train --config config/train.yaml
deepfake-detection train --config config/train.yaml --models efficientnet_b3 --resume runs/model/run/checkpoints/latest.ckpt
```

Install `.[ui]`, `.[models]` or `.[train]` for optional UI, released backends or
training output support. `requirements.txt` installs all runtime features;
`.[ui,models,train,test]` is the complete development profile.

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

## UI and datasets

`ui` accepts `--config PATH` and `--download-weights`. Gradio is imported only when
launching the UI, whose configuration selects models and device. Uploads are
processed locally; exports go to `outputs/cam_exports/`.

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
