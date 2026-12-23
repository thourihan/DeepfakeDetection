# ruff: noqa: INP001,S101
"""Smoke tests to ensure repository structure and Python files parse."""

from __future__ import annotations

import ast
import os
import pathlib


def test_smoke_repo_has_core_files() -> None:
    """Verify key root files and CI directories exist."""
    root = pathlib.Path()
    assert (root / "README.md").exists()
    assert (root / "requirements.txt").exists()
    assert (root / "src/deepfake_detection/__init__.py").is_file()
    assert not list((root / "deepfake_detection").glob("*.py"))
    assert not list((root / "orchestration").glob("*.py"))
    # Ensure CI-critical folders exist
    assert (root / ".github" / "workflows").exists()


def test_smoke_python_files_parse() -> None:
    """Compile all .py files to catch syntax errors without importing packages."""
    excluded = {".git", ".venv", "venv", "data", "runs", "outputs", "__pycache__", "build", "dist"}
    for directory, subdirs, files in os.walk("."):
        subdirs[:] = [name for name in subdirs if name not in excluded]
        for name in files:
            if name.endswith(".py"):
                path = pathlib.Path(directory) / name
                ast.parse(path.read_bytes(), filename=str(path))
