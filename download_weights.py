"""Explicitly download and verify selected v0.3.0 release checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from orchestration.weights import download_config_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/inference.yaml"))
    parser.add_argument("--models", nargs="+", help="Override the config selection")
    args = parser.parse_args()
    for path, downloaded in download_config_weights(args.config, models=args.models):
        print(f"{'Downloaded' if downloaded else 'Verified existing'}: {path}")


if __name__ == "__main__":
    main()
