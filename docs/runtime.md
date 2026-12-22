# Runtime ownership

`deepfake_detection.detector.LoadedDetector` owns one model, transform, class
mapping and device. `load_detector` constructs it from resolved settings and
loads checkpoints without network access. `probabilities` is the single guarded
logit-to-softmax path for both image prediction and dataset evaluation. Grad-CAM
uses its catalogued target and always removes hooks and gradients afterward.

`InferenceService` owns ordered selection, cached detectors, image decoding and
request serialization. It normalizes images with the same `open_rgb` decoder
used by ImageFolder evaluation. Prediction results live in `results.py`; exports
and UI rendering remain adapters around those objects.

Weight preparation is separate: `orchestration.weights.prepare_weights` validates
a full download plan before any download. Service opt-in and weight commands use
that same plan. Existing user checkpoints are preserved by default; explicit
release verification checks the pinned artifact instead.
