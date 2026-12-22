# Training lifecycle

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
`orchestration/training.py`; dataset evaluation remains a thin engine adapter.
