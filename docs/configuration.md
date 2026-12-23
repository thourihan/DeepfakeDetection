# Configuration

Image inference, weights and UI use the bundled `deepfake_detection/predict.yaml`
resource by default. It is installed in the wheel, so these operations work outside
a checkout. The default selects EfficientFormerV2-S1 and stores weights beneath
`weights/` relative to the working directory. Paths in custom configs follow the
same cwd-relative policy; they are not relative to the YAML file.

To customize, save a YAML file such as `my-detectors.yaml` and pass
`--config my-detectors.yaml` or `InferenceService.from_config("my-detectors.yaml")`:

```yaml
mode: predict
device: cpu
models:
  detector:
    architecture: efficientformerv2_s1
    weights: weights/efficientformerv2_s1.pth
    labels: {"0": fake, "1": real}
selection: [detector]
```

`PredictSettings` validates this input and can be passed directly to the service.
Each entry becomes `DetectorSettings` with a resolved identity, image size,
preprocessing and labels. Prediction constructs no dataset/training config.
Unknown fields, invalid selections and missing/conflicting label metadata fail.

Historical `config/inference.yaml`, `train.yaml` and `smoke.yaml` still work.
`deepfake_detection.config_schema.OrchestratorConfig` validates and normalizes these
inputs once, preserving defaults, per-model overrides, transform inheritance and
recognized historical builder identifiers. The shared Python file loader is
`deepfake_detection.settings.load_config`; `load_config()` reads bundled defaults.
Runtime code does not re-merge defaults or translate modern prediction into legacy
configuration.

Dataset commands require a root containing ImageFolder splits/classes. For
`mode: dataset`, omitted/null training settings resolve to `TrainingConfig`
defaults; prediction-only settings leave training absent. The checkout's example
training/evaluation configs refer to sample dataset paths that you must provide.

Legacy image-size precedence is inference override, training override, model size,
model kwargs size, dataset size; training ignores the inference override. Per-model
labels override dataset labels and must agree with saved checkpoint metadata.

Architecture IDs belong to the catalog: `efficientformerv2_s1`,
`efficientnet_b3_legacy` and `faster_vit_2_224` identify the releases.
`timm:efficientnet_b3` is a different topology. Advanced classification accepts
`timm:<model_id>`; CAM/warmup require registered target/head capabilities. Install
`.[models]` for the released EfficientNet/FasterViT backends.

Settings/catalog imports load no PyTorch, UI or training code. Historical YAML
builder names remain identifiers handled by the adapter, including the old
`orchestration.model_registry:*` names; they are not arbitrary Python imports.
Retired `orchestration.*` Python callers should import the corresponding modules
from `deepfake_detection`. See [runtime.md](runtime.md) for ownership.
