"""Compare accumulated optimization with equivalent full-batch updates."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "samples,batch,accum", [(8, 2, 1), (12, 3, 2), (10, 2, 3), (10, 4, 2), (7, 3, 3)]
)
@pytest.mark.parametrize("scaled", [False, True])
def test_updates_and_loss_match_equivalent_batches(samples, batch, accum, scaled):
    from orchestration.engine import _run_epoch

    torch.manual_seed(17)
    model = torch.nn.Linear(3, 2).double()
    reference = copy.deepcopy(model)
    dataset = torch.utils.data.TensorDataset(
        torch.randn(samples, 3, dtype=torch.float64), torch.arange(samples) % 2
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.2)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03, momentum=0.2)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    expected_loss = 0.0
    # One optimizer update on each equivalent large batch is the reference.
    for images, targets in torch.utils.data.DataLoader(
        dataset, batch_size=batch * accum
    ):
        reference_optimizer.zero_grad(set_to_none=True)
        loss = criterion(reference(images), targets)
        expected_loss += loss.item() * len(targets)
        loss.backward()
        reference_optimizer.step()
    result = _run_epoch(
        model,
        loader=torch.utils.data.DataLoader(dataset, batch_size=batch),
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cpu", enabled=scaled, init_scale=128),
        device=torch.device("cpu"),
        accum_steps=accum,
    )
    for actual, expected in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        assert actual.grad is None
    assert result == pytest.approx(expected_loss / samples, rel=1e-10)


@pytest.mark.parametrize("accum", [0, -1])
def test_invalid_accumulation_is_rejected(accum):
    from orchestration.engine import _run_epoch

    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="positive"):
        _run_epoch(
            model,
            loader=[],
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            scaler=torch.amp.GradScaler(enabled=False),
            device=torch.device("cpu"),
            accum_steps=accum,
        )


def test_empty_epoch_is_rejected():
    from orchestration.engine import _run_epoch

    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="empty"):
        _run_epoch(
            model,
            loader=[],
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            scaler=torch.amp.GradScaler(enabled=False),
            device=torch.device("cpu"),
            accum_steps=1,
        )
