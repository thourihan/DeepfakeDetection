"""Explicit training lifecycle, warmup, epochs, and dataset preparation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets

from deepfake_detection.images import open_rgb

from .config import ResolvedModelConfig as EngineConfig
from .model_factory import build_model, resolve_image_size
from .runtime import CheckpointManager, RunContext, apply_seed
from .transforms import TransformSplitConfig, build_transforms

console = Console(stderr=True)


def build_dataloaders(
    *,
    data_root: Path,
    train_split: str,
    val_split: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    transforms_cfg: TransformSplitConfig,
    num_classes: int,
) -> tuple[DataLoader, DataLoader]:
    train_tf = build_transforms(image_size, transforms_cfg.train, train=True)
    eval_tf = build_transforms(image_size, transforms_cfg.eval, train=False)

    train_ds = datasets.ImageFolder(
        data_root / train_split, transform=train_tf, loader=open_rgb
    )
    val_ds = datasets.ImageFolder(
        data_root / val_split, transform=eval_tf, loader=open_rgb
    )

    for split_name, dataset in ((train_split, train_ds), (val_split, val_ds)):
        classes = getattr(dataset, "classes", None)
        if classes is not None and len(classes) != num_classes:
            raise ValueError(
                f"Split '{split_name}' exposes {len(classes)} classes but config expects {num_classes}. "
                "Update config.data.num_classes to match the dataset."
            )

    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise ValueError("Training and validation class mappings differ")

    common: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": False,
    }
    if num_workers > 0:
        common["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Head detection for warmup
# ---------------------------------------------------------------------------


def _find_head(model: nn.Module) -> nn.Module | None:
    """Return the classifier head if it can be located by common attribute names."""
    from deepfake_detection.catalog import architecture

    identity = getattr(model, "_deepfake_architecture", None)
    if identity is None:
        return None
    spec = architecture(identity)
    return model.get_submodule(spec.head) if spec.head else None


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    *,
    run_context: RunContext,
    data_cfg: Any,
    model_cfg: EngineConfig,
) -> dict[str, Any]:
    if (
        model_cfg.training.resume is not None
        and not Path(model_cfg.training.resume).expanduser().is_file()
    ):
        raise FileNotFoundError(
            f"Resume checkpoint not found: {model_cfg.training.resume}"
        )
    apply_seed(run_context.seed)

    device = run_context.device
    use_cuda = device.type == "cuda"
    training_cfg = model_cfg.training
    image_size = resolve_image_size(
        model_cfg.model, training_cfg, model_cfg.inference, data_cfg, train=True
    )
    early_stop_patience: int | None = getattr(training_cfg, "early_stop_patience", None)
    warmup_epochs: int = getattr(training_cfg, "warmup_epochs", 0)

    train_loader, val_loader = build_dataloaders(
        data_root=Path(data_cfg.root).expanduser(),
        train_split=data_cfg.train_split,
        val_split=data_cfg.val_split,
        image_size=image_size,
        batch_size=training_cfg.batch_size,
        num_workers=training_cfg.num_workers,
        transforms_cfg=model_cfg.transforms,
        num_classes=model_cfg.num_classes,
    )

    build_config = model_cfg.model
    if training_cfg.resume is not None:
        kwargs = dict(build_config.kwargs or {})
        if "pretrained" in kwargs:
            kwargs["pretrained"] = False
        build_config = replace(build_config, pretrained=False, kwargs=kwargs)
    model = build_model(build_config, model_cfg.num_classes, image_size=image_size)
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)

    from deepfake_detection.checkpoints import metadata_for

    metadata = metadata_for(model_cfg, image_size, train_loader.dataset.class_to_idx)
    ckpt = CheckpointManager(
        run_context, fingerprint=model_cfg.model_fingerprint, metadata=metadata
    )
    best_metric = float("-inf")
    best_epoch = 0
    start_epoch = 0

    # ---- Main training loop -----------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(), lr=training_cfg.lr, weight_decay=training_cfg.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, training_cfg.epochs)
    )
    scaler = torch.amp.GradScaler(enabled=use_cuda)

    signature = {
        "training": training_cfg.model_dump(exclude={"resume"}),
        "data": {
            **data_cfg.model_dump(),
            "root": str(Path(data_cfg.root).expanduser().resolve()),
        },
        "transforms": model_cfg.transforms.model_dump(),
        "seed": run_context.seed,
        "effective_image_size": image_size,
    }
    epochs_no_improve = 0
    if training_cfg.resume is not None:
        loaded = ckpt.load(
            path=Path(training_cfg.resume),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            signature=signature,
        )
        start_epoch = int(loaded["epoch"]) + 1
        best_metric = float(loaded["best_metric"])
        best_epoch = int(loaded["best_epoch"])
        epochs_no_improve = int(loaded["epochs_no_improve"])
        if not loaded["warmup_completed"]:
            raise ValueError("Only checkpoints after completed warmup support resume")
        console.print(f"[green]Resumed from[/] {training_cfg.resume}")

    # ---- Optional head-only warmup ----------------------------------------
    if warmup_epochs > 0 and training_cfg.resume is None:
        head = _find_head(model)
        if head is None:
            raise ValueError(
                "Head-only warmup requires a catalogued classifier head; set warmup_epochs=0"
            )
        else:
            console.print(
                f"[bold]{model_cfg.name}[/] warmup: {warmup_epochs} epoch(s) "
                "with head-only params"
            )
            for p in model.parameters():
                p.requires_grad = False
            for p in head.parameters():
                p.requires_grad = True

            warm_opt = optim.AdamW(
                head.parameters(),
                lr=training_cfg.lr,
                weight_decay=training_cfg.weight_decay,
            )
            warm_scaler = torch.amp.GradScaler(enabled=use_cuda)

            for wu_epoch in range(warmup_epochs):
                _run_epoch(
                    model,
                    loader=train_loader,
                    optimizer=warm_opt,
                    scaler=warm_scaler,
                    device=device,
                    accum_steps=1,
                )
                val_metrics = _evaluate(model, loader=val_loader, device=device)
                console.print(
                    f"[bold]{model_cfg.name}[/] warmup {wu_epoch + 1}/{warmup_epochs} "
                    f"val_acc={val_metrics['accuracy']:.4f}"
                )

            # Unfreeze everything for the main training loop
            for p in model.parameters():
                p.requires_grad = True

    # ---- Main training loop ----
    stopped = (
        early_stop_patience is not None and epochs_no_improve >= early_stop_patience
    )
    for epoch in range(start_epoch, training_cfg.epochs) if not stopped else ():
        train_loss = _run_epoch(
            model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            accum_steps=training_cfg.accum_steps or 1,
        )
        val_metrics = _evaluate(model, loader=val_loader, device=device)
        scheduler.step()

        is_best = val_metrics["accuracy"] > best_metric
        if is_best:
            best_metric = val_metrics["accuracy"]
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        ckpt.save(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_metric,
            best_epoch=best_epoch,
            scaler=scaler,
            extra={
                "epochs_no_improve": epochs_no_improve,
                "training_signature": signature,
                "warmup_completed": True,
                "val_loss": val_metrics["loss"],
                "train_loss": train_loss,
                "class_to_idx": train_loader.dataset.class_to_idx,
            },
            is_best=is_best,
        )

        console.print(
            f"[bold]{model_cfg.name}[/] epoch {epoch + 1}/{training_cfg.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
            + (
                f" [yellow](no improvement for {epochs_no_improve})[/]"
                if epochs_no_improve
                else ""
            )
        )

        if early_stop_patience is not None and epochs_no_improve >= early_stop_patience:
            console.print(
                f"[yellow]Early stopping[/]: no improvement for {early_stop_patience} epoch(s). "
                f"Best val_acc={best_metric:.4f} at epoch {best_epoch + 1}."
            )
            break

    return {"best_accuracy": best_metric, "best_epoch": best_epoch}


# ---------------------------------------------------------------------------
# Single epoch helpers
# ---------------------------------------------------------------------------


def _run_epoch(
    model: nn.Module,
    *,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    accum_steps: int,
) -> float:
    if accum_steps < 1:
        raise ValueError("accum_steps must be positive")
    model.train()
    running_loss = 0.0
    examples_seen = 0
    # Sum first, then normalize each optimizer update by its actual examples.
    # This also handles a smaller final DataLoader batch within a full window.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, reduction="sum")
    use_cuda = device.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    pending = 0
    pending_examples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        if use_cuda:
            images = images.to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_cuda):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        pending += 1
        pending_examples += targets.size(0)
        examples_seen += targets.size(0)

        if pending == accum_steps:
            _step_accumulated(optimizer, scaler, pending_examples)
            pending = 0
            pending_examples = 0

        running_loss += loss.item()

    if pending > 0:
        _step_accumulated(optimizer, scaler, pending_examples)
    if examples_seen == 0:
        raise ValueError("Cannot train on an empty loader")
    return running_loss / examples_seen


def _step_accumulated(
    optimizer: optim.Optimizer, scaler: torch.amp.GradScaler, examples: int
) -> None:
    """Normalize summed gradients after AMP unscaling and apply one update."""
    scaler.unscale_(optimizer)
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None:
                parameter.grad.div_(examples)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def _evaluate(
    model: nn.Module, *, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return {"loss": total_loss / len(loader), "accuracy": correct / max(total, 1)}
