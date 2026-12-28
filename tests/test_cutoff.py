import pytest
import torch
from torch import nn

from deepfake_detection.detector import LoadedDetector


@pytest.mark.parametrize("p_fake, expected", [(0.65, "real"), (0.75, "fake")])
def test_cutoff_moves_the_decision_to_one_half(p_fake, expected):
    logits = torch.tensor([[p_fake, 1 - p_fake]]).log()
    detector = LoadedDetector(
        "m",
        "m",
        nn.Identity(),
        None,
        False,
        {0: "Fake", 1: "Real"},
        torch.device("cpu"),
        cutoff=0.7,
    )
    probs = detector.probabilities(logits)[0]
    assert detector.labels[int(probs.argmax())].lower() == expected
