# Shared-engine refactor status

PR #51 is merged. It combined RepViT integration, a shared model factory, typed configuration,
and UI initialization fixes. The previously uncommitted work is preserved in
commit `8b00b39` and moves the shared loop into `orchestration/engine.py`, introduces
typed transform configuration, and removes duplicate standalone trainers.
`trainers/imagefolder_classifier.py` is retained as a compatibility import shim.

## Inference checkpoint stabilization

- CLI and UI require explicit trained weights and use exact state-dict matching.
- The release EfficientNet builder preserves the original efficientnet_pytorch
  architecture. Training can still use timm EfficientNet with its own checkpoints.
- The default inference selection uses the released EfficientFormerV2-S1 model.
- Regression tests cover raw/wrapped checkpoints, missing/incompatible weights,
  CLI/UI guards, and optional real release-weight prediction and Grad-CAM checks.

## Remaining follow-ups

The following work remains after the merge:

- Repair auto-resume across timestamped run directories and explicit resume paths;
  verify optimizer, scheduler, and warmup behavior on resumption.
- Verify saved training class mappings in legacy labeled evaluation. The image
  service now resolves checkpoint class metadata and checks explicit UI labels.

## Local verification

Use a CPU PyTorch 2.9 / torchvision 0.24 environment with the model, UI, and test
dependencies installed. Limit CPU threads for small synthetic integration tests:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_checkpoint_loading.py tests/test_orchestrator_integration.py
python -m ruff check .
```

The release-artifact tests automatically skip when the matching `.pth` files are
absent. Download all three v0.3.0 assets to the paths documented in the README to
exercise the actual released weights. These checks establish functional loading
and finite predictions, not model accuracy or calibration.

Verified on 2026-12-21 with CPU PyTorch 2.9.0 / torchvision 0.24.0 and the pinned
model/UI dependencies:

- Checkpoint and training/inference integration suite: 17 passed, including all
  three local release artifacts and an EfficientFormerV2 Grad-CAM export.
- Repository smoke and offline validation suite: 23 passed; three dataset-based
  accuracy tests intentionally deselected to avoid downloading pretrained weights
  and running training experiments during checkpoint stabilization.
- Ruff, `git diff --check`, and `pip check`: passed.

## Independent review fixes

All five findings from review 6449202438 are addressed:

- Pass resolved image sizes into resolution-dependent EfficientFormerV2 models.
- Share image-size precedence across training, evaluation, and UI: phase-specific
  override, training override, model setting, data setting, model default.
- Reject evaluation and calibration splits with the wrong class count; reject
  inconsistent validation/evaluation class mappings.
- Restore validation-selected binary thresholds, ROC-AUC, confusion matrices,
  ROC/confusion plots, and metrics.jsonl. Validation thresholds are not fitted on
  the evaluation split when it is itself the configured validation split.
- Resize completed CAM panels to a common display height without changing model
  inputs, allowing mixed-resolution models in one UI result.

Regression coverage is in tests/test_review_regressions.py and runs in CPU CI.

After these fixes, the complete offline suite passed: 45 tests passed and three
dataset-based accuracy tests were deselected. Ruff and whitespace checks passed.

## Final review fixes

The three findings from review 6449355519 are addressed:

- RGB conversion uses a module-level callable so training and evaluation
  transforms can be pickled for spawned DataLoader workers.
- A per-model transform override only merges flags from splits explicitly
  supplied, preserving defaults for omitted training or evaluation splits.
- An omitted model kind remains distinguishable from an explicit `timm` kind,
  preserving inherited import builders while allowing explicit overrides.

The new tests reproduced six failures before the fixes. Coverage includes actual
spawned workers reading grayscale images, both directions of split inheritance,
empty and kwargs-only import-model overrides, and an explicit timm override.
These tests are included in CPU CI.

Verification after the final fixes: 52 offline tests passed, three dataset-based
accuracy tests were deselected, and Ruff and whitespace checks passed. The local
spawn tests required process socket permissions outside the workspace sandbox.

## Reusable image inference

The public API is now deepfake_detection.InferenceService. Image CLI requests and
the web UI both use its cached models, preprocessing, class mapping, predictions,
and optional Grad-CAM. See [the service guide](inference-service.md) for usage.
New training checkpoints include class_to_idx. Legacy/raw checkpoints need an
explicit data.class_labels mapping, supplied in the release inference config.

## Fresh-clone quickstart

Headless and UI requirements now have separate entrypoints. The README documents
CPU installation, the included samples, image inference, and optional UI startup.
Release downloads are explicit (`--download-weights` or download_missing=True),
size/checksum verified, and never replace existing files. samples/manifest.json
records provenance for two NASA photographs and two StyleGAN faces. These are
functional demos rather than an accuracy benchmark.

Verification for this quickstart: a fresh CPU-only environment installed both
profiles successfully; the headless profile contained no Gradio, torchaudio or
NVIDIA runtime packages. A clean checkout copy with no dataset or weights
downloaded and verified the default release, generated JSON plus Grad-CAM, and
verified the cached artifact on a second command. All three local release
artifacts matched their pinned sizes and digests. The optional UI's localhost
configuration endpoint responded correctly and the server shut down cleanly.
The full suite in the fresh environment passed 81 tests, with three accuracy
training tests deselected; Ruff, whitespace and dependency checks passed.

## Planned structural cleanup

The next cleanup is tracked in [issue #55](https://github.com/thourihan/DeepfakeDetection/issues/55).
See [the refactor plan](refactor-plan.md) for independently scoped issues, prepared
branches, dependencies, compatibility requirements, and merge gates. The plan
prepares implementation; it does not mark any runtime cleanup as completed.
