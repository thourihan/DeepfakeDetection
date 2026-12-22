"""Compatibility entrypoint; prefer `deepfake-detection predict` or `evaluate`."""

from deepfake_detection.cli import legacy_inference as main

if __name__ == "__main__":
    main()
