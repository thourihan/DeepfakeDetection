"""Compatibility entrypoint for `deepfake-detection train`."""

import sys

from deepfake_detection.cli import main as run


def main():
    run(["train", *sys.argv[1:]])


if __name__ == "__main__":
    main()
