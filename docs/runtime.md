# Runtime ownership

- `deepfake_detection.settings` validates/resolves model settings; only historical
  inputs pass through `deepfake_detection.config_schema`.
- `catalog.build_model` constructs models. There is no second builder registry.
- `detector.LoadedDetector` owns a model, transform, labels, device, scores and
  Grad-CAM. Image prediction and dataset evaluation use its guarded softmax path.
- `InferenceService` owns selection, cached detectors, shared RGB/EXIF decoding and
  request locking. Results and visualization remain presentation-only objects.
- `deepfake_detection.weights` validates full download plans before any side effects;
  loading itself never downloads. Existing user checkpoints are preserved.
- `cli.main` owns argument parsing for prediction, weights, UI and dataset commands.
  UI imports are lazy; bundled prediction defaults are read through package resources.
- The CLI calls `training.train_model` or `evaluation.evaluate_model` directly.
  `RunContext.create` owns run directories/snapshots; checkpoint publication and
  resume validation remain in `runtime`. There is no generic mode dispatcher.

The public commands are documented in [cli.md](cli.md); settings and legacy input
migration are in [configuration.md](configuration.md). Training controls and full
state restoration are documented in [training.md](training.md).

Historical cleanup plans/status reports are archived in
[tracker #55](https://github.com/thourihan/DeepfakeDetection/issues/55).
The deletion-focused follow-up is [#80](https://github.com/thourihan/DeepfakeDetection/issues/80).
