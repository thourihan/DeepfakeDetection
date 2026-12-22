# Configuration boundaries

Use `config/predict.yaml` for image inference: it requires models and checkpoint
paths, with no dataset or training block. `PredictSettings` validates this format
and can also be passed directly to `InferenceService`. Unknown fields fail early.
Labels are needed for old raw release files; versioned checkpoints carry them.

Training and dataset evaluation use `config/train.yaml` and the strict
`OrchestratorConfig` schema, which requires an explicit dataset root. Existing
combined YAML files still load through the compatibility input path. Both input
formats use one defaults merge and the same resolved model object; the engine no
longer copies that object into a second configuration container.

Architecture IDs live in `deepfake_detection/catalog.py`. Released EfficientNet is
`efficientnet_b3_legacy`; `timm:efficientnet_b3` is a different architecture.
`efficientformerv2_s1` and `faster_vit_2_224` select the other release topologies.
Advanced classification can use `timm:<model_id>`. An unregistered architecture
has no implied Grad-CAM or warmup capability. Add explicit target/head metadata
in the catalog to support those features. Arbitrary Python import paths in YAML
are retired; the three historical in-repository builders remain readable.

Configuration and catalog imports do not load PyTorch, Gradio, or the training
engine. Models are built lazily when requested, with automatic pretrained
initialization disabled when loading an explicit inference checkpoint.
