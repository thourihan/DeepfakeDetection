# Video detection

`deepfake-detection predict-video clip.mp4` samples frames from a video, scores each one,
and combines the scores into one verdict with a confidence. A still image is treated as a
one-frame video, so the same code path serves both.

```bash
deepfake-detection predict-video clip.mp4 --device cuda
deepfake-detection predict-video clip.mp4 --detector imager-1-pro --frames 8 --aggregation median
```

The output is JSON: `label`, `p_fake`, `confidence` (probability of the reported label),
`threshold`, the per-frame `frame_scores` and `timestamps`, plus the detector name and license.

## Detectors

A detector says how to score frames and how to turn scores into a verdict (frames to sample,
how to combine them, cutoff). Pass a built-in name or the path to a detector directory.

| Detector | What it is |
| --- | --- |
| `clip-probe-mixed` (default) | A logistic-regression head on frozen CLIP ViT-B/16 features, trained here on 1000 real and 1000 fake videos from three generators (ms, t2vz, vc2). The clip is re-encoded through the same fixed chain as the training data before frames are sampled. |
| `imager-1-pro` | Third-party ConvNeXt-Base weights (Apache-2.0) from [Imagers/imager-1-pro](https://huggingface.co/Imagers/imager-1-pro), pinned to one revision and checked by size and SHA-256 before loading. Not trained or modified here. |

A detector directory holds `detector.json` (backbone, normalization, cutoff, frames,
aggregation, whether to re-encode the clip) and `head.npz` (plain arrays, no pickle). The built-in one
is regenerated with `train-detector` (see below).

## Train your own detector

`train-detector` fits a logistic-regression head on a frozen backbone using prepared
GenVidBench frames (see [fast training](fast-training.md)). It reads only the train and
validation splits and picks the regularization strength and the cutoff on validation data;
the test split is never opened.

```bash
deepfake-detection train-detector --data-root data --output my-detector \
  --name my-detector --hold-out t2vz --hold-out vc2
deepfake-detection predict-video clip.mp4 --detector my-detector
```

`--hold-out GENERATOR` (repeatable) keeps that generator's fakes out of both training and
validation. `--backbone` takes any timm model name; normalization comes from the model.
`--limit TEXT` records a known weakness, and the studio shows it next to the verdict.
The built-in detector was produced with:

```bash
deepfake-detection train-detector --data-root data --name clip-probe-mixed \
  --output src/deepfake_detection/detector_data/clip-probe-mixed
```

## Compare detectors

```bash
deepfake-detection benchmark-video --detector clip-probe-mixed imager-1-pro --output report.json
```

Every detector is scored on the same prepared, re-encoded frames. For each generator the
table gives video-level AUC with a 95% bootstrap interval, accuracy at a cutoff chosen on
validation only and at the detector's own cutoff, whether that generator was in the
detector's training data, and milliseconds per frame. Detectors that did not record their
training data show "unknown". Only held-out generators say anything about generalization.

## What the numbers do and do not show

Measured on a small GenVidBench subset (a few hundred clips per test set):

- Real and fake clips in the dataset differ in codec, resolution and frame rate, which gives detectors
  a shortcut. Imager-1-Pro scored 0.94 AUC on one generator before every clip was re-encoded the same way
  and 0.74 after. All our own numbers use re-encoded clips.
- Training on fakes from more generators helped on a generator the model had not seen. For the CLIP
  probe, pika (never trained on) went from 0.84 AUC with one training generator to 0.88 with three.
  Which generator you train on matters more than how many.
- The shipped detector scores 0.92 AUC on pika, which it never saw (0.97 to 0.98 on the generators it
  trained on). Imager-1-Pro scores 0.58 to 0.72 on the same re-encoded clips.
- At the default cutoff the CLIP probe flags about 6% of real test clips as fake and catches about 85% of
  fakes. On pika it catches only about 65%. At 144p and 80 kbit/s it catches 73%. Scores are not calibrated to every kind of video; unusually compressed, tiny
  or very short clips are less reliable.

Inference-time choices, tested on 600 held-out clips: averaging 5 crops per frame gave a small
gain (+0.006 AUC, interval +0.003 to +0.010). Median, 4 frames, 16 frames, flipping and other ways of
combining frames made no clear difference, and averaging with Imager-1-Pro made results worse. The
default stays as it is.

The full tables are in the issue tracker (milestone v0.5.0). The one-off scripts that produced them are not kept in the repository.

## Options

| Flag | Meaning |
| --- | --- |
| `--detector` | Built-in name or detector directory |
| `--frames N` | Frames sampled between 10% and 90% of the clip (default: the detector's setting) |
| `--aggregation` | `mean`, `median`, `trimmed_mean`, `top_quarter`, `logit_mean` |
| `--threshold` | Cutoff for `fake` (default: the detector's setting) |
| `--weights PATH` | External detectors only: use a local copy of the weights |
