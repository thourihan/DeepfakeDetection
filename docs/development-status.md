# Inference-first cleanup status

This cleanup is complete through the final integration into main. Tracker:
[#55](https://github.com/thourihan/DeepfakeDetection/issues/55).

All implementation and review-fix commits from PRs #68–#78 are retained in the
integrated history. Some stacked PRs originally merged into topic branches after
those parents had landed; the final integration brings those later changes into
main as well. The catalog, shared detector, versioned checkpoints, training state
and explicit CLI are therefore part of the same integrated tree.

Codex reviewed the updated heads of #69, #74, #75 and #77 with no remaining findings.
The other six implementation PRs had already been cleared and merged into them.
All twelve child issues and the tracker can close with the final integration.
Task branches are removed only after their tips are verified as ancestors of main.

The final CPU stack passed **154 tests**, including all seven real-release
artifact checks. Four GPU/accuracy cases were explicitly skipped. This includes
all three released model topologies, score/CAM parity and hook cleanup, EXIF
image/dataset parity, valid JSON CLI output, and exact interrupted-versus-full
training comparison with stochastic transforms and dropout. Editable installation
and the console CLI were verified outside the checkout. Ruff and whitespace
checks passed. The installed weight command verified the pinned cache, and an installed CLI
Grad-CAM prediction outside the checkout produced JSON/PNG exports and correctly
reported CPU fallback for a requested CUDA device.

Source metrics after this cleanup: 2,829 physical production-Python lines in 27
files, and 2,745 test lines in 24 files (including support/fixtures). The audit
baseline was 2,546 production lines and 1,667 test lines. Removed legacy paths
accounted for 448 deleted lines; new metadata, state validation and explicit
interfaces account for the net increase. Ownership and behavioral coverage, not
a lower total line count, are the cleanup goal.

These checks establish behavior, not detector calibration or
benchmark accuracy. No GPU execution is claimed.

See [configuration](configuration.md), [checkpoint format](checkpoints.md),
[training lifecycle](training.md), [runtime ownership](runtime.md),
[commands](cli.md), and [contributor setup](../CONTRIBUTING.md). Existing combined
YAML and raw checkpoints remain readable. Arbitrary import builders and implicit
resume are retired, with explicit migration instructions in those guides.

The Gradio UI remains functional through the shared service. A replacement UI,
HTTP serving, new model research and model fusion remain separate follow-ups.
