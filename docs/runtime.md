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

## Local studio

`deepfake_detection.studio` serves packaged HTML/CSS/native JavaScript through a
small optional HTTP adapter. `deepfake-detection ui` launches it in one process;
[the CLI guide](cli.md#local-studio) covers installation, configuration and hosting.
Python callers can construct an app with `create_app(config_path,
download_missing=True, allowed_hosts=["studio.lan"])`.

`GET /api/models` lists configured model identities/display names and the default
selection. `POST /api/analyze?model=NAME&model=NAME` takes the raw image body,
an image content type (or `application/octet-stream`), and `X-Studio-Request: 1`.
The same-origin response contains a unique ID, ordered service prediction metadata,
the effective device, per-model PNG overlay data URLs and a comparison PNG data URL.
The browser creates the JSON/PNG downloads; analysis does not write files on the server.

Images are limited to 10 MiB and 20 megapixels. A service is created once per requested
model and cached until application shutdown. Analysis runs in a worker thread;
overlapping analysis requests receive HTTP 409 rather than starting an unbounded queue.
Invalid uploads/selections fail before model initialization; model failures return a
short HTTP 503 message while details stay in the server log. The launcher limits
concurrent connections and accepts loopback plus explicitly configured hostnames/IPs.
Analysis requires same-origin requests and the studio header; no cross-origin API
is exposed. Server shutdown releases references to the application model cache.
