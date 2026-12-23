# Detector checkpoint format

New training checkpoints use `format: deepfake-detection`, `format_version: 1`,
`model` (a strict state dictionary), and `metadata` containing architecture identity,
number of classes, image size, evaluation preprocessing, and `class_to_idx`.
Optimizer/scheduler state and training progress remain separate top-level fields.
ImageNet initialization is not part of detector metadata or topology identity.

Readers reject unsupported versions, malformed labels, and conflicting architecture,
size or preprocessing before loading parameters. They use PyTorch's restricted
`weights_only=True` loader throughout; never enable arbitrary pickle as a fallback.

Raw release dictionaries and historical `model` / `state_dict` wrappers remain
readable. They cannot supply absent metadata: configure labels and preprocessing
explicitly. There is no automatic rewrite or overwrite of user checkpoints.
To migrate, load a legacy file with its known configuration, validate predictions,
and write a new envelope with complete metadata. Keep the original for comparison.


## Released weights and downloads

The bundled default uses binary fake/real labels and 224-pixel inputs. Download
missing weights explicitly or verify the pinned official files:

```bash
deepfake-detection weights
deepfake-detection weights --models efficientformerv2_s1 efficientnet_b3 faster_vit_2_224
deepfake-detection predict --image samples/real/neil_armstrong.jpg --download-weights
```

For manual downloads, use [release v0.3.0](https://github.com/thourihan/DeepfakeDetection/releases/tag/v0.3.0):

| Asset | Default local path |
| --- | --- |
| `efficientformerv2_s1_v0.3.0.pth` | `weights/efficientformerv2_s1.pth` |
| `efficientnet_b3_v0.3.0.pth` | `weights/efficientnet_b3.pth` |
| `faster_vit_2_224_v0.3.0.pth` | `weights/faster_vit_2_224.pth` |

`weights` verifies existing files as official artifacts using pinned sizes/digests.
Prediction/evaluation `--download-weights` only fills missing compatible releases,
leaving existing custom checkpoints untouched. Publication is atomic and never
replaces an existing destination; failed downloads clean their temporary files.
Custom topology/class-count/label configurations require your own trained weights.
The released EfficientNet uses `efficientnet_b3_legacy`; timm EfficientNet weights
use `timm:efficientnet_b3`. RepViT has no v0.3.0 released checkpoint.
