# Configuration

`config/predict.yaml` is the default for image inference and the UI. It contains
models, weights and labels; no dataset or training configuration is created:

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

`PredictSettings` validates this input and can be passed directly to
`InferenceService`. Each entry becomes a `DetectorSettings` with resolved identity,
size, preprocessing and labels. Unknown fields and invalid selections fail early.
Weights without saved labels need an explicit mapping; checkpoint labels must agree.

Historical `config/inference.yaml`, `train.yaml`, `smoke.yaml`, and Python callers
constructing `OrchestratorConfig` still work via
`deepfake_detection.config_schema.OrchestratorConfig`. The adapter
validates/normalizes those inputs once, including defaults, per-model overrides,
transform inheritance and historical builder names. It returns the same resolved
settings used by modern prediction. Runtime code never merges defaults or converts
prediction settings into legacy configurations. Dataset commands require a root.
For `mode: dataset`, omitted/null training settings resolve to `TrainingConfig`
defaults; prediction-only settings keep training absent.

Legacy image-size precedence remains inference override, training override, model
size, model kwargs size, dataset size; training ignores the inference override.
Per-model labels take precedence over dataset labels and must match saved metadata.
`deepfake_detection.settings.load_config` is the common Python file loader.

The catalog owns construction and capabilities: `efficientformerv2_s1`,
`efficientnet_b3_legacy`, and `faster_vit_2_224` identify the releases.
`timm:efficientnet_b3` is a different topology. Advanced classification supports
`timm:<model_id>`; Grad-CAM/warmup require explicitly registered target/head metadata.
Arbitrary Python import builders remain unsupported. Install `.[models]` for the
released EfficientNet/FasterViT backends; their historical YAML names still resolve.

Settings/catalog imports load no PyTorch, UI or training code. The removed internal
`config`, `model_factory`, `model_registry`, `engine` and `orchestrator` modules are
replaced by this loader, `catalog.build_model`, and direct training/evaluation
functions. Public service/results, root scripts and checkpoint formats are retained.

The old `orchestration.*` Python import paths are retired; import the corresponding
modules from `deepfake_detection` instead. Recognized historical YAML builder names
are configuration identifiers, not Python imports, and remain accepted unchanged.
