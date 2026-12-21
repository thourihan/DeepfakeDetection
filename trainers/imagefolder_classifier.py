"""Backward-compatibility shim.

The training engine has moved to :mod:`orchestration.engine`.
This module re-exports the old public API so any existing scripts importing
from here continue to work during the transition period.

.. deprecated::
    Import directly from ``orchestration.engine`` and
    ``orchestration.transforms`` instead.
"""

from orchestration.engine import EngineConfig as ModelRunConfig  # noqa: F401
from orchestration.engine import (  # noqa: F401
    build_dataloaders,
    run_inference,
    train_model,
)
from orchestration.transforms import TransformConfig, build_transforms  # noqa: F401

__all__ = [
    "ModelRunConfig",
    "TransformConfig",
    "build_dataloaders",
    "build_transforms",
    "run_inference",
    "train_model",
]
