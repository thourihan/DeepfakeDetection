"""Compatibility entrypoint for `deepfake-detection weights`."""

import sys

from deepfake_detection.cli import main as run


def main():
    run(["weights", *sys.argv[1:]])


if __name__ == "__main__":
    main()
