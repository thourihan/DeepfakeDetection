# Image inference service

`deepfake_detection.InferenceService` is the primary Python API for running one
or many detectors on an image. The image CLI and web UI use this same service.
It owns model loading, preprocessing, scoring, class-label resolution, and
Grad-CAM. Models stay loaded for the lifetime of the service instance.

## Python

Run from the repository root after installing the dependencies and downloading
the weights listed in the README (or explicitly enable downloads as below):

```python
from deepfake_detection import InferenceService
from deepfake_detection.visualization import save_result

service = InferenceService.from_config("config/predict.yaml", device="cpu")
result = service.predict("docs/images/donald-trump-real.jpg")
for prediction in result.predictions:
    print(prediction.model_name, prediction.label, prediction.confidence)
    print(prediction.scores)
    heatmap = prediction.heatmap  # H x W float array
    overlay = prediction.overlay  # H x W x 3 uint8 RGB array

print(result.to_dict())  # JSON-ready scores and labels, without image arrays
save_result(result, "outputs/inference")  # explicitly write JSON and a comparison PNG
```

To load several models, install `.[models]` and override the YAML selection:

```python
service = InferenceService.from_config(
    "config/predict.yaml",
    models=["efficientformerv2_s1", "efficientnet_b3", "faster_vit_2_224"],
)
# All three detectors run. Each checkpoint must already exist locally.
result = service.predict("docs/images/donald-trump-real.jpg")
# Reuse a subset in a chosen order without rebuilding the models.
scores = service.predict("docs/images/donald-trump-real.jpg", models=["efficientnet_b3"], gradcam=False)

for result in service.predict_many(["image1.jpg", "image2.jpg"], gradcam=False):
    print(result.to_dict())
```

Inputs may be filesystem paths or PIL images. Images are converted to RGB with
EXIF orientation applied. Each model uses its own resolved input size and eval
transforms. Heatmaps/overlays align with the preprocessed model crop, rather than
the full uncropped input. The presentation helper combines different sizes at a
common display height.

`confidence` and each class probability are softmax values in `[0, 1]`, not
calibrated guarantees of authenticity. The predicted class is the largest score.
Validation-selected thresholds belong to the separate labeled evaluation workflow.
There is no implicit fusion of different models' scores.

`predict_many` streams one result per input in order. One image is processed at a
time; it is not GPU minibatching. Requests on a shared instance are serialized to
prevent overlapping Grad-CAM hooks. Independent processes need their own instance
and model memory. Avoid wrapping service construction in `torch.inference_mode()`.

## CLI

```bash
python inference.py --image docs/images/donald-trump-real.jpg
python inference.py --image image1.jpg image2.jpg --models efficientformerv2_s1 efficientnet_b3 --device cpu
python inference.py --image image1.jpg --no-cam --output-dir outputs/scores
python web_ui.py --config config/predict.yaml
```

The image CLI prints one JSON object per image and explicitly exports result
files. JSON contains class scores and export paths. Grad-CAM comparisons are
saved as PNGs; score-only calls save JSON alone. Filenames are unique per export.

Prediction itself does not create files, launch a UI, or require a dataset.
Initialization may explicitly download weights when download_missing=True. It
imports neither Gradio nor the training implementation. Score-only prediction also avoids
importing the CAM library. The existing `data.root` config field is accepted for
compatibility but no dataset is read during image prediction.

With no `--image`, `python inference.py` retains the existing labeled dataset
evaluation workflow (threshold selection, metrics, and plots).

## Checkpoints and labels

Weights remain explicit and must match the configured architecture and class
count exactly. Relative paths are relative to the working directory, as in the
existing scripts. Unknown, duplicate, empty, and unloaded model selections raise
an error. Missing files fail before any model is constructed. CUDA requests fall
back to CPU with a warning when CUDA is unavailable; `device="cpu"` is explicit.

New training checkpoints include `class_to_idx`, the mapping used by ImageFolder.
The service derives each model's output labels from its checkpoint, so reversed
class indices across models are handled correctly. Explicit model `labels` (or legacy `data.class_labels`)
must agree with checkpoint metadata and cover every output index exactly once.

Older checkpoints and raw state dictionaries have no class metadata. Set their
mapping explicitly, for example for the released binary classifiers:

```yaml
models:
  detector:
    architecture: efficientformerv2_s1
    weights: weights/efficientformerv2_s1.pth
    labels: {"0": fake, "1": real}
```

The supplied release inference config includes this mapping. Custom legacy
checkpoints require the mapping actually used during their training. The service
rejects missing, malformed, or conflicting labels instead of guessing fake/real.
Evaluation verifies saved class mappings. Training
resume uses an explicit checkpoint path; see [training lifecycle](training.md).

## UI integration

`web_ui.py` binds each interface to a service instance, formats the returned
predictions, renders comparison panels, and saves exports. It contains no model
construction, preprocessing, classification, or Grad-CAM implementation. A future
HTTP server or custom frontend can call the same service and render the returned
arrays and metadata. No HTTP API is introduced by this extraction.

## Optional release downloads

Normal service construction is offline. To download missing compatible release
weights at initialization:

```python
service = InferenceService.from_config("config/predict.yaml", download_missing=True)
```

The CLI/UI equivalent is `--download-weights`. To download or verify selected
release files without constructing models, run `python download_weights.py`.
Only the three known v0.3.0 binary, 224-pixel model configurations are mapped to
release assets. Custom architectures/class counts require your trained weights. Release downloads
also require the explicit fake/real labels from the supplied inference config.
Existing inference checkpoints remain untouched. Downloads use pinned sizes and
SHA-256 digests published for the release, and become visible only after
verification. Failed downloads clean their temporary files. An explicit download
command verifies existing release files and errors if they do not match.

For labeled evaluation, `python inference.py --download-weights` downloads only
missing compatible releases and leaves existing custom architectures or fine-tuned
checkpoints alone. Release eligibility and checksum verification of existing files
are reserved for the explicit `python download_weights.py` command.
