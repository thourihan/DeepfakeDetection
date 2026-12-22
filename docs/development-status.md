# Inference-first cleanup status

The implementation is proposed as ten stacked PRs, #69 through #78, linked from
[tracker #55](https://github.com/thourihan/DeepfakeDetection/issues/55). These
changes are implemented and verified locally; they are pending independent review
and merge. Do not interpret this document as a release or a merged-state claim.

Review/merge order:

| PR | Scope |
| --- | --- |
| #69 | Compatibility contract and public behavior tests |
| #70 | Correct sample-based gradient accumulation |
| #71 | Checkpoint/evaluation class-mapping consistency |
| #72 | Remove legacy training module, shim and patch artifact |
| #73 | Installable packaging and explicit test tiers |
| #74 | Architecture catalog and dataset-free strict prediction config |
| #75 | Versioned detector checkpoints and metadata validation |
| #76 | Shared loaded detector, decoding and weight preparation |
| #77 | Explicit full-state training resume, seeding and run IDs |
| #78 | Explicit CLI commands and thin compatibility scripts |

Each PR targets the preceding topic branch, starting from main. Review against
that base. Merge in order with merge commits; if squashing, rebase dependent
branches before continuing. Retarget a dependent PR to main after its parent
lands and confirm its diff and CI again. Do not delete a parent branch before its
dependents have been retargeted. Documentation-plan PR #68 can merge separately.

The final CPU stack passed **141 tests**, including all seven real-release
artifact checks. Four GPU/accuracy cases were explicitly skipped. This includes
all three released model topologies, score/CAM parity and hook cleanup, EXIF
image/dataset parity, valid JSON CLI output, and exact interrupted-versus-full
training comparison with stochastic transforms and dropout. Editable installation
and the console CLI were verified outside the checkout. Ruff and whitespace
checks passed. These checks establish behavior, not detector calibration or
benchmark accuracy. No GPU execution is claimed.

See [configuration](configuration.md), [checkpoint format](checkpoints.md),
[training lifecycle](training.md), [runtime ownership](runtime.md),
[commands](cli.md), and [contributor setup](../CONTRIBUTING.md). Existing combined
YAML and raw checkpoints remain readable. Arbitrary import builders and implicit
resume are retired, with explicit migration instructions in those guides.

The Gradio UI remains functional through the shared service. A replacement UI,
HTTP serving, new model research and model fusion remain separate follow-ups.
