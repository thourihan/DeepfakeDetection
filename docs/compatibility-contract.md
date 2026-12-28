# Compatibility guarantees

These guarantees describe the supported v0.4.0 behavior. Internal module
organization may change while these guarantees remain covered.

## Supported public surface

- `deepfake_detection.InferenceService`, `from_config`, `predict`, `predict_many`,
  `model_names`, and access to the effective `device`.
- Structured `InferenceResult`, `ModelPrediction`, and `ClassScore` objects. Existing
  metadata keys and their meanings remain available; additive metadata is allowed.
- `predict` accepts a PIL image or image path. RGB conversion and EXIF orientation
  precede the model's resolved preprocessing. A path result identifies its source.
- Model selections are ordered, nonempty, unique, and limited to configured/loaded
  models. Calls reuse loaded models. Streams retain input order and do not imply
  minibatching or fusion.
- Class scores are finite softmax probabilities, confidence is the selected score,
  and image prediction chooses argmax. A model's `cutoff` setting shifts the fake logit
  before softmax; the bundled cutoffs apply to the released weights. These scores are
  not calibration guarantees.
- Class labels follow each checkpoint's output order. Malformed/conflicting mappings
  are rejected. Legacy weights need explicit class metadata; labels are not guessed.
- `gradcam=False` avoids CAM calculation and returns no heatmap/overlay. With CAM,
  scores stay unchanged, overlays align with the preprocessed crop, and completed
  requests leave no hooks or parameter gradients behind. Shared-instance requests
  are serialized; concurrent CAM hooks must not overlap.
- Prediction creates no files. Explicit export helpers/CLI/UI may create JSON and
  PNGs with unique filenames. Missing/invalid inputs fail clearly.

## Artifacts and models

Retain strict parameter matching for all three v0.3.0 release files:
EfficientFormerV2-S1, EfficientNet-B3 (the original efficientnet_pytorch topology),
and FasterViT-2-224. Timm EfficientNet training checkpoints are a different identity.

Keep read adapters for raw state dictionaries and historical `model`/`state_dict`
wrappers. New artifacts may adopt a versioned format with complete model,
preprocessing, and label metadata. Unsupported formats or incompatible metadata
must fail before producing a prediction. Never enable unrestricted pickle loading
to support a legacy artifact.

Downloads remain explicit and offline by default. Preserve pinned integrity
verification, temporary-file cleanup, atomic publication and no-overwrite behavior.
Image/evaluation opt-in downloads skip existing user checkpoints. The explicit
weight-preparation command can verify existing official release artifacts.

## CLI and UI migration

The supported launcher is `deepfake-detection` (or the same parser via
`python -m deepfake_detection`), with predict/evaluate/train/weights/ui subcommands.
Historical root scripts and the separate UI command are intentionally retired;
[cli.md](cli.md#migrating-old-commands) records replacements. Image CLI stdout
remains JSON-per-image; diagnostics belong on stderr.

The custom studio calls the shared service and owns presentation/downloads only.
It replaces the Gradio adapter. Browser downloads are explicit; analysis creates
no server-side image/export files. Localhost is the default, with explicit
private-network hosting options documented in [cli.md](cli.md#local-studio).

Historical shipped YAML is read through an isolated adapter. Canonical settings
reject unknown keys. Paths remain relative to the working directory.

## Training and evaluation

Preserve basic ImageFolder training, AMP on supported hardware, early stopping,
best/latest checkpoints, correct gradient accumulation and explicit checkpoint-path
resume. Resume must restore state before any additional warmup. Retain configurable
head warmup for catalog models with an explicit classifier-head capability. Do not
preserve heuristic warmup for unknown builders as a public guarantee.

Fix partial-group accumulation, broken auto/path resume, incomplete seed handling,
run-directory collisions and saved class-mapping verification rather than using
those bugs as reference outputs. Replace ambiguous auto/boolean resume with a
migration message and explicit checkpoint path.

Evaluation retains batching, class-order checks, validation-only binary threshold
selection, ROC-AUC where defined, confusion matrices, plots and JSON metrics.
Calibration is separate from image argmax prediction. Test targets must never fit
their own threshold. Reversed or unrelated saved class mappings must fail or be
explicitly remapped according to a documented policy.

## Retired internal surfaces

The environment-variable training framework, `trainers.imagefolder_classifier`
shim, `test.patch`, `ResolvedModelConfig`/`EngineConfig` conversion layers, internal
orchestrator aliases and arbitrary YAML Python import-builder strings are not
stable public APIs and have been removed. Custom builders use explicit
catalog/timm adapters rather than arbitrary Python import strings.

## Verification gates

- Ordinary CPU CI uses small deterministic fixtures and performs no downloads.
- Integration tests execute actual service/train/evaluation paths, not reimplement
  the operations being tested. Tests must remain usable after file reorganization.
- Release-artifact tests are explicit: provision the three README weight files,
  then check finite scores, correct label metadata and finite aligned CAM outputs.
- On the same CPU, score comparisons use `rtol=1e-5, atol=1e-6`; exact JSON key/label
  contracts and integer shapes do not use tolerances. CAM pixels are not a bitwise
  golden image. Overlay location, dimensions, finite range and score invariance
  protect behavior while allowing supported numerical differences.
- GPU checks are opt-in/manual: record GPU, driver, torch/vision versions and actual
  selected device. Run each released model with and without CAM, compare the same
  input/preprocessing to CPU using `rtol=1e-3, atol=1e-4` as a starting gate, verify
  finite outputs, cleanup and repeat requests, and investigate discrepancies.
  These tolerances are checks to investigate, not a claim of cross-device bitwise
  reproducibility. CPU success alone does not establish GPU correctness.
- Dataset-based training accuracy and network tests are separate opt-in tiers.

`tests/test_compatibility_contract.py` adds behavior characterization around the
public service. Existing checkpoint, download, real-artifact, concurrency, CLI/UI,
training/evaluation and import-boundary tests remain part of the protection set.

The source lives under `src/deepfake_detection/`. Old YAML builder identifiers
remain readable; retired Python import aliases and entrypoint spellings are
covered by migration documentation rather than duplicate implementations.
The public service/results and checkpoint formats remain supported.
