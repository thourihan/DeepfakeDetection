"""Training and inference engine used by the orchestrator.

This module is the single executable backend for all model training and
inference runs.  It is called by :func:`~orchestration.orchestrator.orchestrate`
and should not be imported by standalone scripts — those no longer exist.

Key design decisions
--------------------
- One training loop for all models.  Per-model behaviour is controlled
  entirely via :class:`~orchestration.config_schema.TrainingConfig` fields
  (``warmup_epochs``, ``early_stop_patience``, ``accum_steps``, etc.).
- Warmup (head-only) is supported via ``warmup_epochs > 0``.  During warmup
  only the final classifier layer's parameters receive gradients; after warmup
  all parameters are unfrozen and fine-tuned with a cosine LR schedule.
- AMP + channels_last are enabled automatically on CUDA.
- Gradient accumulation flushes the remaining partial micro-batch at epoch end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets

from .config import ResolvedModelConfig as EngineConfig
from .model_factory import build_model, resolve_image_size
from .runtime import (
    CheckpointManager,
    RunContext,
    load_inference_weights,
    require_num_classes,
    require_weights_path,
    resolve_class_labels,
)
from .transforms import TransformSplitConfig, build_transforms

console = Console()


# ---------------------------------------------------------------------------
# Configuration container passed from orchestrator → engine
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------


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

    train_ds = datasets.ImageFolder(data_root / train_split, transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / val_split, transform=eval_tf)

    for split_name, dataset in ((train_split, train_ds), (val_split, val_ds)):
        classes = getattr(dataset, "classes", None)
        if classes is not None and len(classes) != num_classes:
            raise ValueError(
                f"Split '{split_name}' exposes {len(classes)} classes but config expects {num_classes}. "
                "Update config.data.num_classes to match the dataset."
            )

    common: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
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
    if run_context.seed is not None:
        torch.manual_seed(run_context.seed)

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

    model = build_model(model_cfg.model, model_cfg.num_classes, image_size=image_size)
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

    # ---- Optional head-only warmup ----------------------------------------
    if warmup_epochs > 0:
        head = _find_head(model)
        if head is None:
            console.print(
                f"[yellow]warmup_epochs={warmup_epochs} set but no head layer found; "
                "skipping warmup and training full model from epoch 0.[/]"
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

    # ---- Main training loop -----------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(), lr=training_cfg.lr, weight_decay=training_cfg.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, training_cfg.epochs)
    )
    scaler = torch.amp.GradScaler(enabled=use_cuda)

    resume_flag = (
        str(training_cfg.resume).lower() if training_cfg.resume is not None else ""
    )
    if resume_flag in {"1", "true", "auto", "yes"}:
        loaded = ckpt.load(
            model=model, optimizer=optimizer, scheduler=scheduler, strict=True
        )
        if loaded:
            start_epoch = int(loaded.get("epoch", 0)) + 1
            best_metric = float(loaded.get("best_metric", best_metric))
            best_epoch = int(loaded.get("best_epoch", best_epoch))
            console.print(f"[green]✓ Resumed from[/] {ckpt.latest_path}")

    epochs_no_improve = 0
    for epoch in range(start_epoch, training_cfg.epochs):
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
            extra={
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


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def run_inference(
    *,
    run_context: RunContext,
    data_cfg: Any,
    model_cfg: EngineConfig,
    weights_path: Path | None,
) -> dict[str, Any]:
    weights_path = require_weights_path(weights_path)
    device = run_context.device
    image_size = resolve_image_size(
        model_cfg.model, model_cfg.training, model_cfg.inference, data_cfg
    )
    eval_tf = build_transforms(image_size, model_cfg.transforms.eval, train=False)

    split = model_cfg.inference.split or data_cfg.test_split
    dataset = datasets.ImageFolder(Path(data_cfg.root) / split, transform=eval_tf)
    require_num_classes(dataset, model_cfg.num_classes, split=split)
    if len(dataset) == 0:
        raise FileNotFoundError(f"No images found under {dataset.root}")

    num_workers = (
        model_cfg.inference.num_workers
        if model_cfg.inference.num_workers is not None
        else model_cfg.training.num_workers
    )
    loader = DataLoader(
        dataset,
        batch_size=model_cfg.inference.batch_size or model_cfg.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    model = build_model(
        model_cfg.model, model_cfg.num_classes, image_size=image_size
    ).to(device)
    from deepfake_detection.catalog import identity_for_model

    metadata = load_inference_weights(
        model,
        weights_path,
        expected={
            "architecture": identity_for_model(model_cfg.model),
            "num_classes": model_cfg.num_classes,
            "image_size": image_size,
            "preprocessing": model_cfg.transforms.eval.model_dump(),
        },
    )
    labels = resolve_class_labels(
        metadata, data_cfg.class_labels, model_cfg.num_classes
    )
    expected_mapping = {label: index for index, label in labels.items()}
    if dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "Evaluation class mapping disagrees with checkpoint/configured labels"
        )

    from .evaluation import evaluate_classifier

    val_path = Path(data_cfg.root).expanduser() / data_cfg.val_split
    validation = None
    if model_cfg.num_classes == 2 and val_path.is_dir() and split != data_cfg.val_split:
        validation = datasets.ImageFolder(val_path, transform=eval_tf)
        require_num_classes(validation, model_cfg.num_classes, split=data_cfg.val_split)
        if validation.class_to_idx != dataset.class_to_idx:
            raise ValueError("Validation and evaluation class mappings differ")
    val_loader = (
        DataLoader(validation, batch_size=loader.batch_size, num_workers=num_workers)
        if validation
        else None
    )
    return evaluate_classifier(
        model, loader, val_loader, device, run_context, model_cfg.name, split
    )


__all__ = ["EngineConfig", "build_dataloaders", "train_model", "run_inference"]
