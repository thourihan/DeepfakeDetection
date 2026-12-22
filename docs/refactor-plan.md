# Inference-first cleanup plan

Tracking issue: [#55](https://github.com/thourihan/DeepfakeDetection/issues/55).

Status: completed by the final integration into main. PRs #68–#78 and all their
review fixes are retained in that history. The integrated stack passed 154 tests,
including all seven release-artifact checks; four opt-in GPU/accuracy checks were
skipped. No GPU execution or benchmark accuracy is claimed.

The plan below records the original scope, baseline and review workflow. The
remaining config/compatibility simplification is a future deletion-focused pass,
not an unfinished promise of this completed cleanup.

## Baseline and objective

Baseline: main at `663afa6a0cfc7dda28b79484a357f2871e2ed855`, after PR #54 merged.
The working tree inspected in the audit was identical to that merged tree.

| Area | Files | Physical lines | Estimated code lines |
| --- | ---: | ---: | ---: |
| Production Python | 20 | 2,546 | 1,855 |
| Python tests | 8 | 1,667 | 1,317 |
| Documentation/configuration/other text | 17 | 971 | — |
| All tracked text | 45 | 5,184 | — |

There are also nine binary assets. Counts exclude untracked/ignored datasets,
weights, outputs, environments, caches and Git metadata. Estimated code lines
exclude blank lines, standalone comments and docstrings. Test collection found
84 offline cases plus three dataset-dependent accuracy/training cases.

Success means fewer competing policies, clear ownership, working inference and
maintainable training/evaluation. Source counts are diagnostic, not a target that
justifies removing correctness checks or tests.

## Product and compatibility contract

Issue [#56](https://github.com/thourihan/DeepfakeDetection/issues/56) records the
contract before structural implementation. The default proposed scope preserves:

- Public InferenceService entrypoints and structured results.
- One/many models, subsets, streams, PIL/path inputs and cached reuse.
- Class scores, correct per-checkpoint labels and optional Grad-CAM.
- Correct image orientation/preprocessing and visualization alignment.
- Strict loading and all three v0.3.0 release artifacts, including the original
  efficientnet_pytorch implementation rather than silently substituting timm.
- Explicit/offline-by-default downloads, pinned integrity verification and
  preservation of existing user checkpoints.
- Dataset-free CLI/UI prediction and the current thin UI adapter.
- Labeled evaluation, validation-only calibration, metrics and plots.
- A basic training/export/load lifecycle and explicitly supported resume behavior.

Resolve the policy for optional warmup/AMP/accumulation controls, old YAML and
internal import aliases in #56. Existing documented functionality remains supported
until an intentional removal/migration is recorded. Known incorrect behavior is
fixed rather than frozen into compatibility tests. No GPU bitwise-reproducibility
promise is implied.

## Target ownership

| Responsibility | Single owner |
| --- | --- |
| Model identity, construction and capabilities | Small typed model catalog |
| Input size, normalization and labels | Resolved model/artifact metadata |
| Artifact format and legacy conversion | Versioned checkpoint reader/writer |
| Download eligibility and preparation modes | Shared preparation layer using catalog metadata |
| Cached model, tensors, scores and explanation | Loaded-detector runtime |
| Selection, image requests and results | InferenceService |
| Dataset batching, calibration and reports | Evaluation runner |
| Optimization and resumable training state | Training runner |
| Parsing, presentation and exports | Thin CLI/UI adapters |

Use concrete types at these boundaries. Parse input once into complete runtime
specifications. Retire replaced paths instead of preserving parallel implementations.
Keep legacy artifact/YAML adapters isolated and time-bounded. Do not introduce
plugin discovery, job queues, a custom artifact platform, or an abstract executor
hierarchy for three released models.

## Issues and prepared branches

Every child issue includes scope, acceptance criteria, dependencies and its branch.
Only existing repository labels were used. Issues remain unassigned.

| Issue | Goal | Work branch |
| --- | --- | --- |
| [#56](https://github.com/thourihan/DeepfakeDetection/issues/56) | Compatibility contract and behavior coverage | `test/inference-compatibility-contract` |
| [#57](https://github.com/thourihan/DeepfakeDetection/issues/57) | Delete unused training infrastructure and orphan patch | `refactor/remove-legacy-training` |
| [#58](https://github.com/thourihan/DeepfakeDetection/issues/58) | Installable package and authoritative dependency metadata | `build/package-and-test-layout` |
| [#59](https://github.com/thourihan/DeepfakeDetection/issues/59) | Behavior-based test layout, fixtures, markers and CI | `build/package-and-test-layout` |
| [#60](https://github.com/thourihan/DeepfakeDetection/issues/60) | Model/capability/release catalog | `refactor/model-catalog-and-config` |
| [#61](https://github.com/thourihan/DeepfakeDetection/issues/61) | Strict inference/training settings; resolve once | `refactor/model-catalog-and-config` |
| [#62](https://github.com/thourihan/DeepfakeDetection/issues/62) | Versioned artifact/checkpoint contract and legacy readers | `refactor/versioned-checkpoints` |
| [#63](https://github.com/thourihan/DeepfakeDetection/issues/63) | Evaluate using verified checkpoint class mappings | `fix/evaluation-class-mapping` |
| [#64](https://github.com/thourihan/DeepfakeDetection/issues/64) | Correct partial gradient accumulation | `fix/partial-gradient-accumulation` |
| [#65](https://github.com/thourihan/DeepfakeDetection/issues/65) | Simplify training lifecycle, resume, seeds and run state | `refactor/training-lifecycle` |
| [#66](https://github.com/thourihan/DeepfakeDetection/issues/66) | One loaded-detector path for images and evaluation | `refactor/unified-detector` |
| [#67](https://github.com/thourihan/DeepfakeDetection/issues/67) | Explicit commands and thin public adapters | `refactor/explicit-cli-adapters` |

Packaging and test layout share a branch because installed imports replace the
per-file sys.path workarounds. Catalog and configuration share a branch because
configuration should resolve catalog identities rather than invent another model
specification. Shared branches can close both issues in one coherent PR only when
both sets of acceptance criteria pass. Otherwise split the work into sequential
PRs from updated main; do not expand one PR just to match this initial branch map.

## Dependency order

```mermaid
flowchart TD
    C["#56 Compatibility contract"] --> L["#57 Remove legacy code"]
    C --> P["#58 Packaging"]
    C --> A["#64 Partial accumulation fix"]
    C --> E["#63 Evaluation class mappings"]
    P --> T["#59 Test layout and tiers"]
    C --> T
    T --> M["#60 Model catalog"]
    M --> F["#61 Strict configuration"]
    F --> K["#62 Versioned checkpoints"]
    K --> R["#66 Shared detector runtime"]
    E --> R
    R --> S["#65 Training lifecycle"]
    A --> S
    R --> U["#67 Explicit CLI and adapters"]
```

The diagram summarizes the main ordering; the complete prerequisite lists are in
the individual issues. The implementation uses a linear PR stack so all work can
be reviewed before any architecture changes merge.

## Execution waves

1. **Establish the contract (#56).** Document public surfaces, intentional breaks,
   test tiers and numerical tolerances. Existing tests are the starting point,
   supplemented where they currently simulate implementation or miss a boundary.
2. **Land small correctness fixes and deletion (#64, #63, #57).** Keep accumulation
   and class-mapping changes in separate bug-fix PRs with failing-then-passing
   regressions. Delete legacy material in a separate behavior-preserving PR.
   Inspect external/documented compatibility before removing the trainer shim.
3. **Make development reliable (#58, #59).** Verify editable installs outside the
   checkout, preserve CPU/CUDA selection, consolidate fixtures and install-aware
   imports, and replace filename-based CI selection with explicit markers.
4. **Simplify model/configuration/artifact boundaries (#60, #61, #62).** Land catalog
   ownership before changing schema resolution, then define the canonical artifact
   with small read adapters for existing releases. Keep the quickstart working at
   each merge; do not create another permanent configuration or loading path.
5. **Unify execution (#66).** Both image inference and labeled evaluation use the
   same loaded detector. Keep evaluation calibration separate from image argmax
   predictions. Remove the old loading/scoring implementation when parity passes.
6. **Finish training and command boundaries (#65, #67).** Repair explicit resume,
   warmup ordering, state restoration, seeds and collision-safe run creation using
   the final shared contracts. Separate predict/evaluate dispatch and keep
   documented script wrappers only for the agreed migration window.
7. **Measure and hand off.** Compare source counts, configuration stages, duplicated
   policies and test cost with the baseline. Verify release artifacts and the clean
   quickstart. Then start the HTTP/custom UI work against the stable service.

This is primarily serial integration. Independent issues improve reviewability;
there is little benefit in simultaneous edits to shared engine/configuration files
in a repository this size. Land one ownership change at a time and update dependent
branches after each merge.

## Branch and PR workflow

All ten implementation branches were created remotely at `663afa6`. They are
reserved starting points, not frozen integration branches or completed solutions.
Before starting an unused branch, advance it to current main:

The implementation stack is:

| PR | Goal | Base |
| --- | --- | --- |
| [#69](https://github.com/thourihan/DeepfakeDetection/pull/69) | Contract | main |
| [#70](https://github.com/thourihan/DeepfakeDetection/pull/70) | Accumulation | #69 branch |
| [#71](https://github.com/thourihan/DeepfakeDetection/pull/71) | Evaluation mappings | #70 branch |
| [#72](https://github.com/thourihan/DeepfakeDetection/pull/72) | Legacy deletion | #71 branch |
| [#73](https://github.com/thourihan/DeepfakeDetection/pull/73) | Packaging/test layout | #72 branch |
| [#74](https://github.com/thourihan/DeepfakeDetection/pull/74) | Catalog/config | #73 branch |
| [#75](https://github.com/thourihan/DeepfakeDetection/pull/75) | Checkpoints | #74 branch |
| [#76](https://github.com/thourihan/DeepfakeDetection/pull/76) | Shared detector | #75 branch |
| [#77](https://github.com/thourihan/DeepfakeDetection/pull/77) | Training state | #76 branch |
| [#78](https://github.com/thourihan/DeepfakeDetection/pull/78) | Explicit CLI | #77 branch |

Review each PR against its named base and merge in that order. Use merge commits
to preserve stack ancestry, or rebase dependent branches after squashing. Retarget
a dependent PR to main after its parent lands, inspect the resulting diff and CI,
and only then remove the old base branch. Documentation PR #68 is independent.

Final local verification: 141 tests passed with all seven real-release artifact
checks; four opt-in GPU/accuracy checks skipped. All three released models passed
Grad-CAM checks. CPU interrupted/resumed training matched exactly. Installed
commands worked outside the checkout, including cache verification and a Grad-CAM
prediction reporting CPU fallback when CUDA was requested. Ruff/whitespace checks
passed. No GPU execution or benchmark accuracy is claimed.

Final physical-Python counts are 2,793 production lines in 27 files and 2,619 test
lines in 24 files, versus 2,546 and 1,667 at audit time. The 448-line legacy deletion
is offset by explicit metadata/state/CLI validation; source reduction alone was
not the success criterion.

For each implementation PR:

- Name the issue(s) and explain the concrete before/after behavior or responsibility
  removed. Use closing references only when the relevant acceptance criteria pass.
- Keep pure moves/deletions distinct from semantic changes in commits and review.
- Add a regression for known bugs before fixing them; avoid preserving their output
  as a reference result.
- Run focused tests first, then the relevant integration/CI tier. Changes affecting
  model construction, preprocessing, labels, weights or CAM also require real
  release-artifact verification and the clean quickstart.
- Request an independent review of the changed boundaries, reproduce findings and
  address them with focused commits. Review is evidence in addition to CI.
- Merge after review and applicable checks pass. Retarget/rebase dependent branches after
  their parent merges. Delete completed branches after their children are updated.

No runtime cleanup implementation is part of the documentation-plan PR. It references
#55; merging it must not close the tracking issue or any unfinished child issue.

## Verification and merge gates

| Change | Required evidence |
| --- | --- |
| Legacy deletion | No in-repo callers or unresolved documented compatibility; baseline behavior retained |
| Packaging/tests | Fresh editable/headless/UI installs; imports outside checkout; deterministic ordinary CI |
| Model/config/checkpoint | All three released artifacts; strict failures for incompatible metadata; round trips |
| Detector/CAM | Score/label parity, model reuse/subsets, mixed sizes, finite aligned overlays, hook cleanup |
| Evaluation | Saved mapping consistency; validation-only calibration; unchanged valid metrics/exports |
| Training | Reference gradient updates; resume vs uninterrupted run; seed/run-ID behavior |
| CLI/UI | Dataset-free prediction; explicit dispatch; valid JSON stdout and helpful diagnostics |

Ordinary CI must not silently start a dataset download, pretrained download or GPU
training because data happened to be present. Artifact/GPU/accuracy checks are
explicit tiers with documented setup. CPU was verified in the audit; GPU changes
need a recorded GPU check rather than an assumption that CPU coverage is enough.

## Completion and deferred work

Close #55 only after required child issues are closed or explicitly descoped with
a rationale, compatibility migrations are documented, old paths are removed, and
release/quickstart verification plus final metrics are recorded.

New model exploration (#4, #36, #37), model fusion (#5), distributed training,
experiment-tracking integrations and the replacement UI/HTTP features are outside
this cleanup. Keep the current UI functional as a thin adapter throughout.
