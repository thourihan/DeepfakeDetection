# Training lifecycle

For a small video-derived dataset and a one-command cached-feature baseline, see
[the GenVidBench fast-training recipe](fast-training.md).

Install `python -m pip install ".[train]"` for training, adding `models` when using
the released EfficientNet/FasterViT backends.

Fresh training seeds Python, NumPy and PyTorch before model/data construction.
Head-only warmup requires a registered head capability. It runs once before full
fine-tuning; warmup interruptions require a fresh run. Main epochs support AMP,
sample-normalized gradient accumulation, cosine scheduling and early stopping.

Resume is an explicit path, for example `training.resume: runs/model/<run>/checkpoints/latest.ckpt`.
`auto`, booleans and implicit searches are rejected. A new uniquely named run
records the parent checkpoint through its resolved configuration. Resume restores
model, optimizer, scheduler, scaler, epoch, best metric, patience counter, and
Python/NumPy/Torch CPU/CUDA RNG state before further training. It does not repeat
warmup or download ImageNet initialization. Save files publish atomically.
The new run also preserves the historical `best.ckpt`, even if no resumed epoch
improves or no epochs remain. Keep `best.ckpt` beside `latest.ckpt` when moving
checkpoints: a latest checkpoint from a later epoch cannot stand in for the best
weights. A missing or inconsistent companion fails clearly before training.

Resume requires a complete new-format training checkpoint and the original data,
preprocessing, schedule, seed and training controls. Keep the planned total epoch
count unchanged: a deliberate new schedule is a new training run. Historical
checkpoints without complete state remain usable for inference.

Checkpoints occur at main-epoch boundaries. An interrupted epoch is replayed from
the preceding completed checkpoint. CPU regression tests compare uninterrupted
and resumed runs exactly, including stochastic transforms and dropout, with zero
workers. Worker processes restart each epoch to avoid carrying uncheckpointed
worker RNG state. CUDA kernels and changes in device/library versions can still
prevent bitwise reproducibility; GPU parity is a separate opt-in check.

Run IDs combine microseconds and a random suffix, and run creation refuses an
existing directory. Snapshots record resolved model/transforms/training/data,
effective device and seed. Training implementation is isolated in
`src/deepfake_detection/training.py`; dataset evaluation is implemented in
`src/deepfake_detection/evaluation.py`.
