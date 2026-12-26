# A short GenVidBench training experiment

This recipe trains a small image detector on sampled video frames and reports
video-level results. It uses the existing trainer and saves a full checkpoint
usable by the service, CLI and studio with Grad-CAM.

## Setup and two commands

From this checkout, install once in the existing environment:

```bash
python -m pip install -e '.[train]'
```

The recipe needs `unrar` (Ubuntu: `sudo apt install unrar`, from multiverse). Ubuntu's
`7zip` package omits RAR decompression and fails with "Unsupported Method". OpenCV handles
video decoding; there is no separate FFmpeg executable requirement.

Download the three archives and labels into the ignored data directory:

```bash
hf download jian-0/GenVidBench \
  GenVidBench/Pair1/vript.rar \
  GenVidBench/Pair1/ms.rar \
  GenVidBench/Pair1/pika.rar \
  GenVidBench/Pair1_labels.txt \
  --repo-type dataset \
  --revision 701cafb6f999d7ea0cbf3c354df6177311a4d824 \
  --local-dir /home/tim/code/DeepfakeDetection/data/genvidbench/raw
```

Then prepare, train and report in one command:

```bash
deepfake-detection train --recipe genvidbench-fast \
  --data-root /home/tim/code/DeepfakeDetection/data --device cuda
```

To fine-tune the whole backbone instead (flip augmentation, lr 3e-4, early stopping on
validation loss), use `--recipe genvidbench-finetune`. It reuses the prepared frames in
`frames-v1`, so there is no new extraction, and writes to `runs/genvidbench-finetune/`.

Real and fake clips in GenVidBench differ in codec, size and frame rate. Add
`--normalized-clips` (with `genvidbench-fast` or `-finetune`) to re-encode every clip through
one fixed chain first; frames are cached per video, so only the first run pays for it.
`--recipe genvidbench-diverse` fine-tunes on a re-encoded subset with the same 1000 real and
1000 fake videos, but fakes spread over ms, t2vz and vc2 (needs the two archives below).
`--architecture timm:efficientnet_b3` swaps the backbone of any recipe.

Two further recipes reuse the same archives and labels. `--recipe genvidbench-large`
trains EfficientNet-B3 on 4,500 videos per class (up to 6 scenes per source video)
and writes `frames-v2-large/`. `--recipe genvidbench-multigen` additionally trains on
fakes from ms, t2vz and vc2 and needs two more archives:

```bash
hf download jian-0/GenVidBench GenVidBench/Pair1/t2vz.rar GenVidBench/Pair1/vc2.rar \
  --repo-type dataset --revision 701cafb6f999d7ea0cbf3c354df6177311a4d824 \
  --local-dir /home/tim/code/DeepfakeDetection/data/genvidbench/raw
```

All recipes share the same validation and test videos; pika is always the held-out
test generator.

The public download is approximately 60.3 GB and requires no approval. Existing
downloads are reused. The training command does not download video archives;
the pretrained MobileNet initialization is downloaded on first use if missing.
Allow extra disk space for selected extracted clips and JPEG frames. Only selected
videos are extracted into temporary storage; they are removed after preprocessing.

## Dataset and reporting protocol

Source: [GenVidBench](https://github.com/genvidbench/GenVidBench), the AAAI 2026
AI-generated video benchmark. The dataset is published under CC BY-NC 4.0; follow
the authors' terms and citation when using it. Downloads and labels are pinned to
the revision above, with label-file integrity and archive sizes checked locally.

| Split | Real videos | Fake videos | Fake generator |
| --- | ---: | ---: | --- |
| Train | 1,000 | 1,000 | ModelScope |
| Validation | 200 | 200 | ModelScope |
| Test | 200 | 200 | Pika, excluded from training/validation |

The selection uses seed 42 and a stable source-group hash. Real scenes are grouped
by their original source video, with one selected scene per source. Fake videos
share a group by prompt UUID across generator variants. A group can occur in only
one split. Labels come from the official manifest, translated to the checkpoint's
fake/real class mapping rather than assuming the same numeric label order.

Four evenly spaced interior frames are selected per video: 8,000 training frames,
1,600 validation frames and 1,600 test frames. All classes use the same 256-pixel
square crop and JPEG encoding before the model's 224-pixel inference transforms.
The crop covers scene content rather than requiring a face. Failures to extract
or decode selected inputs stop preparation instead of silently changing the split.

This is a **small source-disjoint, generator-held-out subset experiment**, not the
paper's full cross-source benchmark. Report the subset/protocol name, counts, seed,
revision and video-level metrics together. Real examples come from Vript in every
split, so this does not independently measure transfer to a new real-video source.

## Model and time budget

MobileNetV4 Conv Small uses the ImageNet-pretrained
`mobilenetv4_conv_small.e2400_r224_in1k` backbone from our pinned timm dependency.
The two-class model has about 2.50M parameters. Fixed train/validation features are
computed once per run, using inference transforms and frozen batch normalization.
Only the 2,562-parameter linear classifier is trained, for at most 30 epochs with
validation-accuracy early stopping. No backbone updates or repeated backbone
backpropagation are needed. Cached features are kept in RAM for that run.

The target is an experiment comfortably below an hour once frames are prepared.
A synthetic forward-only check on the RTX 5060 Laptop GPU measured about 1,900
images/s at batch size 32; that excludes archive extraction, image decoding and
training/reporting overhead. Real dataset quality and end-to-end time are measured
when you run the recipe, not inferred from this throughput check.

The default full-fine-tuning trainer remains available through `--config`.
`training.strategy: linear_probe` enables the same cached path for configurations
with a registered linear classifier. Warmup must be zero. This strategy always
uses fixed inference transforms during feature extraction.

## Outputs

Each run creates a unique directory under `runs/genvidbench-fast/`:

- `checkpoints/best.ckpt` and `latest.ckpt`: complete model and training state.
- `logs/training.jsonl`: epoch, train loss, validation loss/accuracy and elapsed time;
  the same losses and accuracy are printed during training.
- `plots/loss.png`: training and validation loss curves.
- `logs/video_metrics.json`: validation/test video AUROC, accuracy, balanced
  accuracy, real/fake confusion matrices, counts and protocol metadata.
- `logs/video_predictions.csv`: per-video scores, labels, source groups and generators.
- `logs/dataset_manifest.json`: exact video selection, sampled frames and timestamps.
- `config_snapshot.json` and `predict.json`: resolved run settings and ready-to-use
  inference configuration.

The best checkpoint is selected using validation frame accuracy. Final video scores
are mean frame `P(fake)`. The decision threshold is selected on validation video
scores once and reused for test reporting; test results do not select checkpoints
or thresholds. Reported video AUROC does not depend on that threshold.

Prepared frames are reused on subsequent runs. Missing frames fail clearly instead
of training on an incomplete cache. Resume uses the same recipe plus an explicit
`--resume /absolute/path/to/latest.ckpt`; retain its companion `best.ckpt`.
Use `predict.json` with `predict --config PATH --image PATH` or `ui --config PATH`
to inspect the resulting detector. Studio video playback itself is separate work.
