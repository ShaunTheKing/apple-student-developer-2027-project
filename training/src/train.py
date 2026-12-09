"""Train the Mouse Grimace Scale model.

Run from the repository root:

    # Smoke test, no dataset and no network needed:
    python -m training.src.train --synthetic

    # Real data (a folder containing labels.csv plus the face crops):
    python -m training.src.train --data-dir training/data/figshare --output-dir training/runs/grimace

What this script does, in order:

1. Load (or generate) the label manifest and split it by mouse.
2. Build ``GrimaceNet`` and train with one cross-entropy loss averaged over the
   five action-unit heads.
3. After every epoch, score the validation mice and keep the best checkpoint.
4. Write ``best.pt`` plus ``train_metrics.json`` so the run is reproducible and
   auditable later.

The held-out test mice are *not* looked at here. ``training.src.eval`` owns that.
"""

from __future__ import annotations

import argparse
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    ACTION_UNITS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainConfig,
    select_device,
    set_seed,
    write_json,
)
from .datasets import (
    MANIFEST_NAME,
    GrimaceFaceDataset,
    generate_synthetic_dataset,
    mouse_ids_in,
    read_manifest,
    split_by_mouse_id,
)
from .eval import evaluate_split
from .models import build_model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the grimace model (five action units, scores 0-2 each)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Folder holding labels.csv and the face images. Required unless "
        "--synthetic or --manifest is passed (with --synthetic, defaults to "
        "training/data/synthetic_sample).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Label CSV, if it is not <data-dir>/labels.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("training/runs/grimace"),
        help="Where best.pt and train_metrics.json go (default: %(default)s).",
    )
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument(
        "--backbone",
        type=str,
        default=TrainConfig.backbone,
        help="Any timm model name (default: %(default)s). Keep it small: the 8-bit "
        "Core ML export has to fit the app's size budget.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Start from random weights instead of downloading ImageNet weights.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a generated fake dataset (created if missing) and never download "
        "weights, so the pipeline can be smoke-tested offline.",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> TrainConfig:
    """Turn CLI flags into the config that gets stored in the checkpoint."""
    return TrainConfig(
        backbone=args.backbone,
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        # Synthetic images are unrelated to ImageNet, and downloading weights
        # needs the network, so --synthetic always trains from scratch.
        pretrained=not args.no_pretrained and not args.synthetic,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def prepare_data(
    args: argparse.Namespace, config: TrainConfig
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Locate (or create) the manifest and return ``(manifest, train, val, test, is_synthetic)``."""
    data_dir = args.data_dir
    if data_dir is None and args.manifest is None:
        if args.synthetic:
            data_dir = Path("training/data/synthetic_sample")
        else:
            raise SystemExit(
                "Pass --data-dir (or --manifest) for real data, or pass --synthetic "
                "to run a smoke test on generated fake images."
            )

    manifest = args.manifest or (data_dir / MANIFEST_NAME)

    if not manifest.is_file():
        if not args.synthetic:
            raise SystemExit(
                f"no label manifest at {manifest}\n"
                "Point --data-dir at a folder containing labels.csv, pass --manifest, "
                "or use --synthetic to generate a fake dataset."
            )
        print(f"[data] no manifest at {manifest}; generating a synthetic sample")
        manifest = generate_synthetic_dataset(
            data_dir, image_size=config.image_size, seed=config.seed
        )

    is_synthetic = args.synthetic or (manifest.parent / ".synthetic_dataset").is_file()
    if is_synthetic and not args.synthetic:
        print(
            "[data] WARNING: detected synthetic marker in data folder; marking this "
            "run as synthetic so fake results are never logged as real."
        )

    rows = read_manifest(manifest)
    train_rows, val_rows, test_rows = split_by_mouse_id(
        rows, config.train_ratio, config.val_ratio, config.seed
    )

    # A silent leak would make every number in the results table meaningless, so
    # check the invariant instead of trusting the split function.
    train_mice = set(mouse_ids_in(train_rows))
    val_mice = set(mouse_ids_in(val_rows))
    test_mice = set(mouse_ids_in(test_rows))
    if (train_mice & val_mice) or (train_mice & test_mice) or (val_mice & test_mice):
        raise RuntimeError("mouse leakage between splits - this is a bug, not a data problem")

    print(
        f"[data] {len(rows)} rows / {len(mouse_ids_in(rows))} mice from {manifest}\n"
        f"[data] train {len(train_rows):>5} rows ({len(train_mice)} mice) | "
        f"val {len(val_rows):>4} rows ({len(val_mice)} mice) | "
        f"test {len(test_rows):>4} rows ({len(test_mice)} mice)"
    )
    if not val_rows:
        print(
            "[data] WARNING: no validation mice, so best.pt will simply be the last "
            "epoch. Add more mice to get model selection."
        )
    if not test_rows:
        print(
            "[data] WARNING: no held-out test mice, so training.src.eval will have "
            "nothing honest to report."
        )

    return manifest.resolve(), train_rows, val_rows, test_rows, is_synthetic


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """One pass over the training rows."""
    model.train()

    loss_sum = 0.0
    loss_count = 0
    correct = 0
    total_units = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)  # (batch, 5, 3)

        # Reshaping (B, 5, 3) -> (B*5, 3) makes a single cross-entropy call
        # average the loss over all five heads. That is exactly "mean
        # cross-entropy across the action units": no head dominates just because
        # it is easier, and a head that stops learning still pulls on the loss.
        loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * targets.numel()
        loss_count += targets.numel()
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        total_units += targets.numel()

    return {
        "loss": loss_sum / max(1, loss_count),
        "mean_action_unit_accuracy": correct / max(1, total_units),
    }


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def build_checkpoint(
    model: nn.Module,
    config: TrainConfig,
    manifest: Path,
    split_info: dict[str, Any],
    test_rows: Sequence[dict[str, Any]],
    epoch: int,
    val_metrics: dict[str, Any] | None,
    synthetic: bool,
) -> dict[str, Any]:
    """Everything evaluation and export need, and nothing pickled.

    Deliberately only plain Python types plus tensors: that keeps
    ``torch.load(..., weights_only=True)`` usable, which is the safe way to load
    a checkpoint you did not personally write.
    """
    return {
        "model_state_dict": model.state_dict(),
        "config": config.to_dict(),
        "action_units": list(ACTION_UNITS),
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "manifest": str(manifest.resolve()),
        "split_info": split_info,
        # The literal held-out rows, so evaluation never has to guess.
        "test_rows": [dict(row) for row in test_rows],
        "epoch": epoch,
        "val_metrics": val_metrics,
        "selection": "best mean validation action-unit accuracy",
        "synthetic": synthetic,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)

    if config.epochs < 1:
        raise SystemExit(f"--epochs must be >= 1, got {config.epochs}")
    if config.batch_size < 1:
        raise SystemExit(f"--batch-size must be >= 1, got {config.batch_size}")

    set_seed(config.seed)
    device = select_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest, train_rows, val_rows, test_rows, is_synthetic = prepare_data(args, config)
    if is_synthetic:
        config.pretrained = False

    # num_workers=0: the images are tiny and multiprocessing is the most common
    # source of mysterious Colab/Windows failures. Raise it only if loading
    # becomes the bottleneck.
    loader_kwargs: dict[str, Any] = {
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
    }
    manifest_dir = manifest.parent
    shuffle_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        GrimaceFaceDataset(
            train_rows, manifest_dir, train=True, image_size=config.image_size
        ),
        batch_size=config.batch_size,
        shuffle=True,  # reshuffles every epoch, so batch order is not a fixed pattern
        generator=shuffle_generator,
        **loader_kwargs,
    )
    val_loader = (
        DataLoader(
            GrimaceFaceDataset(
                val_rows, manifest_dir, train=False, image_size=config.image_size
            ),
            batch_size=config.batch_size,
            shuffle=False,
            **loader_kwargs,
        )
        if val_rows
        else None
    )

    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    # AdamW: Adam with decoupled weight decay. For a small pretrained backbone
    # this converges quickly at lr=1e-3 without a scheduler, which keeps the
    # first version of the pipeline simple.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[model] {config.backbone} + {len(ACTION_UNITS)} heads, "
        f"{parameter_count:,} parameters, device={device}, "
        f"pretrained={config.pretrained}"
    )

    split_info = {
        "seed": config.seed,
        "ratios": {
            "train": config.train_ratio,
            "val": config.val_ratio,
            "test": config.test_ratio,
        },
        "rows": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "mouse_ids": {
            "train": mouse_ids_in(train_rows),
            "val": mouse_ids_in(val_rows),
            "test": mouse_ids_in(test_rows),
        },
    }

    checkpoint_path = args.output_dir / "best.pt"
    history: list[dict[str, Any]] = []
    best_epoch: int | None = None
    best_score: tuple[float, float] | None = None
    best_val_metrics: dict[str, Any] | None = None

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)

        val_metrics = (
            evaluate_split(model, val_loader, device, criterion) if val_loader else None
        )

        # Model selection on validation action-unit accuracy, tie-broken by lower
        # validation loss. Without a validation split there is nothing to select
        # on, so every epoch overwrites best.pt and the last one wins.
        score = (
            (
                val_metrics["mean_action_unit_accuracy"],
                -(val_metrics["loss"] or 0.0),
            )
            if val_metrics is not None
            else None
        )
        improved = best_score is None or (score is not None and score > best_score)

        if improved:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save(
                build_checkpoint(
                    model,
                    config,
                    manifest,
                    split_info,
                    test_rows,
                    epoch,
                    val_metrics,
                    synthetic=is_synthetic,
                ),
                checkpoint_path,
            )

        elapsed = time.perf_counter() - started
        record: dict[str, Any] = {
            "epoch": epoch,
            "train": train_metrics,
            "seconds": round(elapsed, 2),
        }
        if val_metrics is not None:
            record["val"] = val_metrics

        message = (
            f"[epoch {epoch}/{config.epochs}] "
            f"train loss {train_metrics['loss']:.4f} | "
            f"train AU acc {train_metrics['mean_action_unit_accuracy']:.3f}"
        )
        if val_metrics is not None:
            message += (
                f" | val loss {val_metrics['loss']:.4f}"
                f" | val AU acc {val_metrics['mean_action_unit_accuracy']:.3f}"
                f" | val pain acc {val_metrics['pain_accuracy']:.3f}"
            )
        message += f" | {elapsed:.1f}s" + ("  *saved" if improved else "")
        print(message)
        history.append(record)

    train_metrics_path = args.output_dir / "train_metrics.json"
    payload: dict[str, Any] = {
        "synthetic": bool(is_synthetic),
        "config": config.to_dict(),
        "data": {"manifest": str(manifest), "split_info": split_info},
        "model": {
            "backbone": config.backbone,
            "parameters": parameter_count,
            "device": str(device),
        },
        "epochs": history,
        "best": {
            "epoch": best_epoch,
            "val_metrics": best_val_metrics,
            "checkpoint": str(checkpoint_path),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "timm": timm.__version__,
            "platform": platform.platform(),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if is_synthetic:
        payload["warning"] = (
            "SYNTHETIC SMOKE TEST - the images are drawn shapes, so these numbers say "
            "nothing about real mouse data. They only prove the pipeline runs."
        )
    write_json(train_metrics_path, payload)

    print(f"[done] best epoch {best_epoch} -> {checkpoint_path}")
    if best_val_metrics is not None:
        print(
            f"[done] validation AU accuracy "
            f"{best_val_metrics['mean_action_unit_accuracy']:.3f}"
        )
    if is_synthetic:
        print("[done] WARNING: synthetic data - these metrics are not real results")
    print(f"[done] metrics -> {train_metrics_path}")
    print(
        "[next] python -m training.src.eval "
        f"--checkpoint {checkpoint_path} --data-dir {args.data_dir}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
