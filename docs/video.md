# Video detection

`deepfake-detection predict-video clip.mp4` samples frames from a video, scores each one,
and combines the scores into one verdict with a confidence. A still image is treated as a
one-frame video, so the same code path serves both.

```bash
deepfake-detection predict-video clip.mp4 --device cuda
deepfake-detection predict-video clip.mp4 --frames 8 --aggregation median
```

The output is JSON: `label`, `p_fake`, `confidence` (probability of the reported label),
`threshold`, the per-frame `frame_scores` and `timestamps`, plus the detector name and license.

## Final test

The shipped detector was scored once, with nothing tuned, on all 2,000 videos of
[GenBuster-Bench++](https://huggingface.co/datasets/l8cv/GenBuster-Bench-plusplus) (MIT),
which shares no file with any data used to build or choose it.

| Measure | Result | 95% interval |
| --- | ---: | --- |
| AUC | 0.910 | 0.897 to 0.921 |
| Fakes caught at the default cutoff | 55% | 52% to 58% |
| Real clips flagged at the default cutoff | 5.3% | 3.9% to 6.7% |
| Fakes caught with the cutoff set for 5% false alarms | 54% | 47% to 63% |

The clips are not labeled by generator, so there is no per-generator breakdown.

With the model already loaded, a 5 s, 1024 px clip takes about 2.5 s on a laptop RTX 5060,
mostly re-encoding. A single command-line run takes about 12 s including startup.

## Detectors

A detector says how to score frames and how to turn scores into a verdict (frames to sample,
how to combine them, cutoff). Pass a built-in name or the path to a detector directory.

| Detector | What it is |
| --- | --- |
| `clip-probe-mixed` (default) | A logistic-regression head on frozen CLIP ViT-B/16 features, trained here on 1000 real and 1000 fake videos from three generators (ms, t2vz, vc2). The clip is re-encoded through the same fixed chain as the training data before frames are sampled. |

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
deepfake-detection benchmark-video --detector clip-probe-mixed my-detector --output report.json
```

Every detector is scored on the same prepared, re-encoded frames. For each generator the
table gives video-level AUC with a 95% bootstrap interval, accuracy at a cutoff chosen on
validation only and at the detector's own cutoff, whether that generator was in the
detector's training data, and milliseconds per frame. Detectors that did not record their
training data show "unknown". Only held-out generators say anything about generalization.

## Results

Measured on a small GenVidBench subset (a few hundred clips per test set):

- Real and fake clips in the dataset differ in codec, resolution and frame rate, which gives detectors
  a shortcut. A public detector (Imager-1-Pro) scored 0.94 AUC on one generator before every clip was re-encoded the same way
  and 0.74 after. All our own numbers use re-encoded clips.
- Training on fakes from more generators helped on a generator the model had not seen. For the CLIP
  probe, pika (never trained on) went from 0.84 AUC with one training generator to 0.88 with three.
  Which generator you train on matters more than how many.
- The shipped detector scores 0.92 AUC on pika, which it never saw (0.97 to 0.98 on the generators it
  trained on). That public detector scores 0.58 to 0.72 on the same re-encoded clips, which is why we do not ship it.
- At the default cutoff the CLIP probe flags about 6% of real test clips as fake and catches about 85% of
  fakes. On pika it catches only about 65%. At 144p and 80 kbit/s it catches 73%. Scores are not calibrated to every kind of video; unusually compressed, tiny
  or very short clips are less reliable.

Inference-time choices, tested on 600 held-out clips: averaging 5 crops per frame gave a small
gain (+0.006 AUC, interval +0.003 to +0.010). Median, 4 frames, 16 frames, flipping and other ways of
combining frames made no clear difference, and averaging with that public detector made results worse. The
default stays as it is.

The full tables are in the issue tracker (milestone v0.5.0). The one-off scripts that produced them are not kept in the repository.

## Other real footage and newer generators

The numbers above compare fakes with real clips from one collection (Vript). To check
them, the shipped detector was also scored on 200 real clips each from MSR-VTT and
[GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini), and on
200 fakes each from four generators in GenBuster that it never saw. All clips went
through the same re-encoding chain, with 4 frames per video.

At the shipped cutoff it flags 6.5% of Vript, 7% of GenBuster and 3% of MSR-VTT real
clips as fake. With the cutoff set for 5% false alarms on one collection, the other two
see 1% to 13%. The three real collections get similar scores (AUC between pairs 0.45 to
0.56, where 0.5 means no difference).

The information to tell them apart is there, though: a linear probe on the CLIP backbone
features separates the collections with AUC 0.86 (GenBuster vs Vript, 95% interval
0.82 to 0.90) to 0.996 (GenBuster vs MSR-VTT, 0.99 to 1.00). A head trained on one real collection could learn that instead of
what is fake, so this has to be rechecked for every new detector.

Newer generators are the weak point:

| Generator | AUC vs Vript real | AUC vs GenBuster real | AUC vs MSR-VTT real | Caught at cutoff |
| --- | ---: | ---: | ---: | ---: |
| CogVideoX | 0.85 | 0.86 | 0.91 | 46% |
| EasyAnimate | 0.88 | 0.89 | 0.92 | 64% |
| HunyuanVideo | 0.71 | 0.73 | 0.79 | 19% |
| LTX-Video | 0.81 | 0.83 | 0.88 | 37% |

The 95% intervals are about ±0.05 or less. GenBuster's real and fake clips share one
format (1024x1024 HEVC, 24 fps, 5 s), so format differences do not explain its column.

Shrinking clips to 192 or 128 px before the usual resize changed no AUC by more than
0.006 on 600 older GenVidBench clips, so native resolution is not inflating those
scores. It does lower the share of fakes caught at the fixed cutoff.

These are development sets, and all four generators are open models.

Two upgrades were tried and not adopted: training on some of these newer generators, and a
larger backbone (PE-Core L). Both looked much better on the development sets, but neither
passed a check on 497 Sora clips from
[ComGenVid](https://huggingface.co/datasets/OmerXYZ/comgenvid), a collection no model
had trained on. Details are in
[issue #109](https://github.com/thourihan/DeepfakeDetection/issues/109).

To run this on your own prepared collections:

```bash
deepfake-detection prepare-clips clips/real --output data/sources/dev \
  --source msrvtt --label real --split test
deepfake-detection prepare-clips clips/fake --output data/sources/dev \
  --source mine --label fake --generator some-model --split test
deepfake-detection benchmark-video --extra-frames data/sources/dev
```

`prepare-clips --max-side N` shrinks every clip first, to check for resolution shortcuts.

## Options

| Flag | Meaning |
| --- | --- |
| `--detector` | Built-in name or detector directory |
| `--frames N` | Frames sampled between 10% and 90% of the clip (default: the detector's setting) |
| `--aggregation` | `mean`, `median`, `trimmed_mean`, `top_quarter`, `logit_mean` |
| `--threshold` | Cutoff for `fake` (default: the detector's setting) |
