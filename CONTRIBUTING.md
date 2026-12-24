# Development and verification

Use Python 3.12+ and install the PyTorch 2.9 / torchvision 0.24 wheels for your
hardware first, as described in the README. From the checkout root:

```bash
python -m pip install -e '.[ui,models,train,test]'
python -m pytest -q
python -m ruff check .
```

pyproject.toml is the dependency source of truth. The single requirements.txt selects
the full runtime profile; optional profiles use pyproject extras. Versions are
not duplicated.
An installed CPU wheel satisfies the pinned PyTorch requirement and is not
replaced with CUDA merely by installing the project.

Ordinary tests use CPU, deterministic fixtures, and no external downloads.
Tests are grouped by behavior. Factories live in tests/support.py and are exposed
as make_dataset/write_config fixtures by conftest.py. Add behavior-oriented tests;
do not reproduce the implementation inside a test or add repository path hacks.

Markers classify unit and integration checks, with explicit additional opt-in
for artifact, gpu, accuracy and network cases. Examples:

```bash
python -m pytest -q -m 'unit or integration'
DEEPFAKE_WEIGHTS_DIR=/absolute/path/to/weights python -m pytest -q -m artifact --run-artifact
python -m pytest -q -m gpu --run-gpu
DEEPFAKE_SAMPLE_DATA=/absolute/path/to/dataset python -m pytest -q -m accuracy --run-accuracy --run-network
```

Release artifact tests use DEEPFAKE_WEIGHTS_DIR, falling back to weights/ in the
checkout. They never download files themselves. Accuracy tests can fetch pretrained
weights and train models, and require both explicit flags even when data exists.
GPU tests skip clearly when CUDA is unavailable. The normal suite never switches
to CUDA just because a machine has a GPU.

The `src/deepfake_detection/` layout requires an installation (editable or wheel)
before importing the runtime. Do not add `src/` to PYTHONPATH. To verify the same
installation users receive, build both distributions and install the wheel in a
fresh environment with the appropriate PyTorch wheels:

```bash
python -m pip install build
python -m build
python -m pip install "$(ls dist/*.whl)[ui,models,train,test]"
python -m pytest -q -m 'unit or integration'
```

CI uses the built wheel, including an import and command smoke test from outside
the checkout. Configuration and image paths remain explicit user inputs; examples
using relative paths should be run from the checkout root. Wheels and source
archives contain the runtime, bundled prediction defaults and studio assets. Use a Git
checkout for development, tests, dataset configuration examples, sample images,
docs and the research paper. The only console command is deepfake-detection; use
its ui subcommand for the optional browser interface.

Run prediction/weights/UI without --config to exercise the packaged defaults from
an unrelated directory. Dataset examples require explicit --config paths outside
the checkout. CI must test the built wheel, including resource loading and lazy
UI help, rather than relying on an editable source tree. Generated files belong
under ignored build/dist/cache/output directories and must not be committed.

The studio frontend is plain HTML/CSS/native JavaScript in
`src/deepfake_detection/studio/static/`; it needs no Node tooling. Use an editable
installation while changing assets, then verify the built wheel.
`tests/test_cli.py::test_installed_ui_serves_packaged_assets_and_shuts_down` checks
the actual launcher from an unrelated directory and is included in CPU CI. For
browser review, upload a sample, compare models, download PNG/JSON, replace the
image and test a narrow viewport; check both normal and error states.
