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
