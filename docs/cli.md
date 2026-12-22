# Commands

Install with `python -m pip install -e '.[ui,models,train,test]'`, or omit extras for the core
runtime. Add `ui` for Gradio, `models` for released EfficientNet/FasterViT, and
`train` for training terminal output. `requirements.txt` retains the full profile;
headless/UI requirement files select the smaller core/UI profiles.
The console entrypoint and `python -m deepfake_detection` are equivalent.
With the `ui` extra, launch Gradio via `deepfake-detection-ui` or
`python -m deepfake_detection.web_ui`.

```bash
deepfake-detection weights --config config/predict.yaml
deepfake-detection predict --config config/predict.yaml --image samples/real/neil_armstrong.jpg --device cpu
deepfake-detection predict --image first.jpg second.jpg --models efficientformerv2_s1 efficientnet_b3 --no-cam
deepfake-detection evaluate --config config/inference.yaml --device cpu
deepfake-detection train --config config/train.yaml
deepfake-detection train --config config/train.yaml --models efficientnet_b3 --resume runs/model/run/checkpoints/latest.ckpt
```

Prediction needs images and checkpoints, never a dataset. Each stdout line is a
JSON result retaining `source`, `predictions`, `exports`, and adding
`effective_device`. Diagnostics go to stderr; the effective device reflects CUDA
fallback. Exported JSON/PNG files retain their existing format. `--no-cam` skips
heatmaps. Downloads are opt-in; `weights` explicitly verifies official artifacts,
while prediction/evaluation downloads preserve existing user checkpoints.

Evaluation requires an explicit labeled dataset config. Train requires a training
config; `--resume` selects exactly one model. `--models` and `--device` are
available for both. These commands never infer another operation from missing
arguments.

Root scripts remain compatibility wrappers. `inference.py --image ...` delegates
to predict; its historical no-image evaluation mode prints a deprecation message
to stderr and delegates to evaluate. `train.py` and `download_weights.py` delegate
to train and weights. `web_ui.py` delegates to the packaged UI and continues to use the public inference service;
UI replacement remains a separate product change.

When running outside this checkout, provide explicit config and checkpoint paths.
The installed package imports independently of cwd; example configs and sample
images remain repository resources, not files installed in the wheel. Relative
paths in a user-supplied config continue to resolve against the working directory.
