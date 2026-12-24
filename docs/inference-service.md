# Image inference service

`deepfake_detection.InferenceService` is the public API for one or many detectors.
The CLI and UI use the same cached models, class mappings and Grad-CAM path.

```python
from deepfake_detection import InferenceService
from deepfake_detection.visualization import save_result

service = InferenceService.from_config(device="cpu")
result = service.predict("samples/real/neil_armstrong.jpg")
for prediction in result.predictions:
    print(prediction.model_name, prediction.label, prediction.confidence)
    print(prediction.scores)
    heatmap = prediction.heatmap  # H x W float array
    overlay = prediction.overlay  # H x W x 3 uint8 RGB array

print(result.to_dict())  # JSON-ready scores; arrays remain on the result object
save_result(result, "outputs/inference")  # explicit JSON/PNG export
```

The default configuration is a packaged resource; no checkout is needed. Model
weights must already exist, or enable `download_missing=True` explicitly. Relative
weights, image and output paths resolve against the working directory. Supply a
custom path to `from_config(path)` or pass validated `PredictSettings` to the
constructor. See [configuration.md](configuration.md) for an example.

## Multiple models and streams

Install `.[models]` for the additional released backends, then select them:

```python
service = InferenceService.from_config(
    models=["efficientformerv2_s1", "efficientnet_b3", "faster_vit_2_224"],
    device="cpu",
    download_missing=True,
)
result = service.predict("samples/real/neil_armstrong.jpg")
scores = service.predict("samples/real/neil_armstrong.jpg", models=["efficientnet_b3"], gradcam=False)
for result in service.predict_many(["image1.jpg", "image2.jpg"], gradcam=False):
    print(result.to_dict())
```

Selections are ordered, nonempty, unique and limited to loaded/configured models.
`model_names` lists the loaded order; `device` reports the effective device. Models
stay loaded for the service lifetime. Streams are serial image processing, without
fusion or implied GPU minibatching. Shared-instance requests are locked so CAM
hooks cannot overlap. Separate processes need separate instances/model memory.

## Inputs and outputs

Inputs are PIL images or filesystem paths. RGB conversion and EXIF orientation
precede each model's resolved transforms. Scores are finite softmax probabilities;
`confidence` is the maximum score and image prediction uses argmax. They are not
calibrated guarantees of authenticity. Validation thresholds apply only to labeled
dataset evaluation.

CAM heatmaps and overlays align with the preprocessed crop, not necessarily the
full original image. Presentation combines different model resolutions at a common
display height. `gradcam=False` skips CAM work and leaves heatmap/overlay unset.
CAM calls remove hooks and parameter gradients. Avoid constructing a service
inside `torch.inference_mode()`.

Prediction itself writes no files or starts servers. `save_result` and the CLI
write explicit exports; the studio offers downloads through the browser. `to_dict()` includes source and score
metadata, excluding arrays. See [cli.md](cli.md) for stdout and export behavior.

## Labels, checkpoints and UI

Weights must exactly match the configured topology and class count. Labels come
from checkpoint metadata or explicit configuration; conflicting/malformed mappings
are rejected. Raw release files need explicit fake/real labels, supplied by the
bundled defaults. The released EfficientNet topology differs from timm EfficientNet.
See [checkpoints.md](checkpoints.md) for formats, filenames and download verification.

`deepfake-detection ui` serves the local studio and caches a service per requested
model. It formats results and returns overlays/comparisons for browser downloads,
without writing server-side exports. It contains no alternate prediction/CAM implementation.
Other frontends can call the same service and render its arrays and metadata.
