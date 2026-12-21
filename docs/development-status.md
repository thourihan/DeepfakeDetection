# Shared-engine refactor status

PR #51 combines RepViT integration, a shared model factory, typed configuration,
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

## Remaining merge gates

Keep PR #51 in draft until these are addressed:

- Restore or explicitly resolve evaluation feature parity with main: ROC-AUC,
  validation-based thresholds, confusion matrices, ROC plots, and weight downloads.
- Repair auto-resume across timestamped run directories and explicit resume paths;
  verify optimizer, scheduler, and warmup behavior on resumption.
- Make UI/training/evaluation image-size resolution consistent for custom configs,
  and verify dataset class ordering and class labels remain consistent.
- Run CI on the final branch and review the complete refactor, including the
  deleted trainer entrypoints and compatibility shim.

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
