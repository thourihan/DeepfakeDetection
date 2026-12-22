# Inference-first cleanup status

The implementation is pending independent review and merge into main. Tracker:
[#55](https://github.com/thourihan/DeepfakeDetection/issues/55).

Codex cleared six PRs. They were merged into their stack parents because those
parents had findings; main has not received the unreviewed parent changes.

| Open PR, in review/merge order | Included cleared PRs | Review fix |
| --- | --- | --- |
| #69 Contract and foundation | #70, #71, #72, #73 | Compatibility tests included by CPU marker discovery |
| #74 Model catalog/config | — | Carry per-model labels into dataset evaluation |
| #75 Checkpoints/shared runtime | #76 | Normalize supported architecture aliases |
| #77 Training lifecycle/CLI | #78 | Preserve the actual historical best checkpoint on resume |

Each remaining PR targets the preceding parent, starting from main. Request a
fresh review against the updated head. Merge in this order with merge commits;
if squashing, rebase dependent branches before continuing. Retarget each child
to main after its parent lands and verify its diff/CI before removing the old
base branch. Documentation-plan PR #68 remains separate and has no Codex review.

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
