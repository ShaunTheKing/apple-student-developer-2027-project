"""Evaluate a checkpoint on the held-out test split.

Run from the repository root:

    python -m training.src.eval \
        --checkpoint training/runs/synthetic/best.pt \
        --data-dir training/data/synthetic_sample \
        --output-dir training/runs/synthetic

Why a separate script instead of a flag on ``train.py``? Because the test split
has to stay untouched while hyperparameters are being chosen. Anything the
training loop looks at becomes a tuning signal, so only this script reads the
test mice, and it runs once at the end.

What is reported, and what each number means:

* per-action-unit accuracy - 0/1/2 exact match, five numbers. This is where you
  find out that, say, whisker change is learned but ear position is not.
* mean action-unit accuracy - the average of those five.
* pain / no-pain accuracy - a total score of ``PAIN_THRESHOLD_TOTAL`` (3) or more
  counts as "pain". This is a *prototype threshold*, not a validated clinical
  cut-off; the app must present the score as an estimate for a human to check.
* Pearson r - correlation between the model's expected total score (0-10) and
  the human total score (0-10). The published automated-grimace benchmark is
  around r = 0.75, so that is the number to compare against. If either series
  has zero variance (for example a test split where every mouse scored the
  same) the correlation is mathematically undefined and is reported as null
  with a note, never as a fabricated 0.0.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    ACTION_UNITS,
    PAIN_THRESHOLD_TOTAL,
    TrainConfig,
    select_device,
    set_seed,
    write_json,
)
from .datasets import (
    MANIFEST_NAME,
    GrimaceFaceDataset,
    read_manifest,
    split_by_mouse_id,
)
from .models import build_model, predict_total_score


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def pearson_r(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Pearson correlation coefficient, or ``None`` when it is undefined.

    Written with numpy directly instead of importing scipy: it is four lines,
    and scipy is a large dependency we would then have to explain in CREDITS.md.

    Undefined cases: fewer than two points, or zero variance in either series
    (``np.corrcoef`` would return NaN there, which is easy to mistake for a real
    number in a results table).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size:
        raise ValueError(f"series length mismatch: {x.size} vs {y.size}")
    if x.size < 2:
        return None

    centred_x = x - x.mean()
    centred_y = y - y.mean()
    denominator = float(np.sqrt((centred_x**2).sum() * (centred_y**2).sum()))
    if denominator == 0.0:
        return None

    return float((centred_x * centred_y).sum() / denominator)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Run the model over one split and return every metric we report.

    ``criterion`` is optional so training can reuse this for validation loss
    while evaluation can skip the loss entirely.

    Binary pain accuracy uses ``argmax_total`` (the integer score the app would
    show); Pearson r uses ``expected_total`` (the continuous estimate), because
    correlating a coarse integer with a human total throws away information.
    """
    model.eval()

    per_action_unit_correct = torch.zeros(len(ACTION_UNITS), dtype=torch.long)
    num_images = 0
    loss_sum = 0.0
    loss_count = 0

    expected_totals: list[np.ndarray] = []
    human_totals: list[np.ndarray] = []
    predicted_pain: list[np.ndarray] = []
    actual_pain: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)  # (B, 5, 3)

        if criterion is not None:
            # Same flattening trick as in training: (B, 5, 3) -> (B*5, 3) makes
            # cross-entropy average over all five heads at once.
            loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss_sum += loss.item() * targets.numel()
            loss_count += targets.numel()

        per_action_unit_correct += (logits.argmax(dim=-1) == targets).sum(dim=0).cpu()
        num_images += targets.shape[0]

        expected_total, argmax_total = predict_total_score(logits)
        row_totals = targets.sum(dim=-1)

        expected_totals.append(expected_total.cpu().numpy())
        human_totals.append(row_totals.cpu().numpy())
        predicted_pain.append(
            (argmax_total >= PAIN_THRESHOLD_TOTAL).cpu().numpy().astype(bool)
        )
        actual_pain.append((row_totals >= PAIN_THRESHOLD_TOTAL).cpu().numpy().astype(bool))

    if num_images == 0:
        raise ValueError("evaluate_split got an empty loader; nothing to evaluate")

    expected = np.concatenate(expected_totals)
    human = np.concatenate(human_totals)
    predicted_pain_array = np.concatenate(predicted_pain)
    actual_pain_array = np.concatenate(actual_pain)

    per_au = {
        action_unit: float(correct / num_images)
        for action_unit, correct in zip(ACTION_UNITS, per_action_unit_correct.tolist())
    }

    correlation = pearson_r(expected, human)
    if correlation is None:
        correlation_note = (
            "Pearson r is undefined for this split: either there are fewer than two "
            "images, or one of the two score series has zero variance (every mouse got "
            "the same total). Reported as null rather than 0.0."
        )
    else:
        correlation_note = None

    return {
        "num_images": num_images,
        "loss": (loss_sum / loss_count) if loss_count else None,
        "per_action_unit_accuracy": per_au,
        "mean_action_unit_accuracy": float(np.mean(list(per_au.values()))),
        "pain_accuracy": float((predicted_pain_array == actual_pain_array).mean()),
        "pain_threshold": PAIN_THRESHOLD_TOTAL,
        "predicted_pain_count": int(predicted_pain_array.sum()),
        "human_pain_count": int(actual_pain_array.sum()),
        "mae_total_score": float(np.mean(np.abs(expected - human))),
        "mean_expected_total": float(expected.mean()),
        "mean_human_total": float(human.mean()),
        "pearson_r": correlation,
        "pearson_r_note": correlation_note,
    }


# ---------------------------------------------------------------------------
# Test-split resolution
# ---------------------------------------------------------------------------


def resolve_test_rows(
    checkpoint: dict[str, Any],
    config: TrainConfig,
    data_dir: Path | None,
    manifest_path: Path | None,
) -> tuple[list[dict[str, Any]], Path, str]:
    """Recover exactly the mice that were held out during training.

    Returns ``(test_rows, manifest_dir, source_description)``. ``manifest_dir``
    is the folder that relative ``image_path`` values are resolved against.

    Preferred source is the checkpoint, which stores the literal test rows, so
    evaluation cannot silently pick up a manifest that changed since training.
    If ``--data-dir`` is passed explicitly, we use it to locate the images (so
    checkpoints remain portable across Colab / Drive paths). If a checkpoint
    was written without stored rows, we fall back to re-running the same
    deterministic split from the manifest and the same seed.
    """
    stored_rows = checkpoint.get("test_rows")
    if stored_rows:
        stored_manifest = checkpoint.get("manifest")
        if data_dir is not None:
            manifest_dir = data_dir
        elif manifest_path is not None:
            manifest_dir = manifest_path.parent
        elif stored_manifest:
            manifest_dir = Path(stored_manifest).parent
        else:
            raise SystemExit(
                "Checkpoint has no saved manifest path; pass --data-dir so images can be found."
            )
        return list(stored_rows), manifest_dir, "checkpoint"

    if manifest_path is not None:
        manifest = manifest_path
    elif data_dir is not None:
        manifest = data_dir / MANIFEST_NAME
    else:
        raise SystemExit(
            "Checkpoint does not store test_rows; pass --data-dir or --manifest."
        )
    rows = read_manifest(manifest)
    _, _, test_rows = split_by_mouse_id(
        rows, config.train_ratio, config.val_ratio, config.seed
    )
    return test_rows, manifest.parent, f"recomputed from {manifest} with seed {config.seed}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a grimace checkpoint on its held-out test mice."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to best.pt written by training.src.train.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Folder holding labels.csv and the images. Optional when the "
        "checkpoint stores test rows at the original path; pass it explicitly "
        "if the dataset moved (e.g. across Colab sessions).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Label CSV, if it is not <data-dir>/labels.csv. Only needed when the "
        "checkpoint does not already store its test rows.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where eval_metrics.json goes (default: next to the checkpoint).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    checkpoint_path: Path = args.checkpoint
    if not checkpoint_path.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")

    # weights_only=True: we only ever store plain Python values and tensors in a
    # checkpoint, so there is no reason to allow arbitrary pickled objects.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if "config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise SystemExit(
            f"{checkpoint_path} is not a grimace checkpoint "
            "(missing 'config' or 'model_state_dict')"
        )

    config = TrainConfig.from_dict(checkpoint["config"])
    set_seed(config.seed)  # transforms are deterministic; this is belt and braces

    device = select_device()
    output_dir = args.output_dir or checkpoint_path.parent
    synthetic = bool(checkpoint.get("synthetic", False))

    test_rows, manifest_dir, split_source = resolve_test_rows(
        checkpoint, config, args.data_dir, args.manifest
    )
    if not test_rows:
        raise SystemExit(
            "This checkpoint has no held-out test rows: the split produced an empty "
            "test set (probably fewer than two mice). Nothing to evaluate."
        )

    # pretrained=False: our own weights are loaded below, and evaluation must
    # never need the network.
    model = build_model(config, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = GrimaceFaceDataset(
        test_rows, manifest_dir, train=False, image_size=config.image_size
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # order must not matter for any metric here
        num_workers=0,  # tiny data; worker processes only add failure modes
    )

    metrics = evaluate_split(model, loader, device)
    test_mice = sorted({row["mouse_id"] for row in test_rows})

    notes = {
        "pain_threshold": (
            f"A total score of {PAIN_THRESHOLD_TOTAL} or more is treated as 'pain' for "
            "the binary accuracy. Prototype heuristic, not a validated clinical cut-off."
        ),
        "pearson_r": (
            "Correlation between the model's expected total score (0-10) and the human "
            "total score (0-10), on held-out mice only."
        ),
        "pearson_r_note": metrics["pearson_r_note"],
        "test_split": "Grouped by mouse_id: no mouse appears in more than one split.",
    }
    if synthetic:
        notes["warning"] = (
            "SYNTHETIC SMOKE TEST - these images are drawn shapes, so these numbers say "
            "nothing about real mouse data. Use them only to check the code runs."
        )

    # A single-class test split makes binary accuracy trivially 100% (or 0%).
    # Saying so out loud is cheaper than having someone quote it as a result.
    single_class = metrics["human_pain_count"] in (0, metrics["num_images"])
    if single_class:
        notes["pain_accuracy_note"] = (
            "The held-out test mice all fall on the same side of the pain threshold, so "
            "pain accuracy here is trivial and meaningless. Report per-action-unit "
            "accuracy and Pearson r instead, or add more mice."
        )

    payload = {
        "checkpoint": str(checkpoint_path),
        "config": config.to_dict(),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_test_images": metrics["num_images"],
        "num_test_mice": len(test_mice),
        "test_mice": test_mice,
        "test_split_source": split_source,
        "split_info": checkpoint.get("split_info"),
        "synthetic": synthetic,
        "metrics": metrics,
        "notes": notes,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    metrics_path = write_json(output_dir / "eval_metrics.json", payload)

    # Human-readable summary, so a Colab run is readable without opening the JSON.
    print(f"[eval] checkpoint      : {checkpoint_path}")
    print(f"[eval] device          : {device}")
    print(f"[eval] test images     : {metrics['num_images']} from {len(test_mice)} mice")
    print(f"[eval] split source    : {split_source}")
    print("[eval] per-action-unit accuracy:")
    for action_unit, accuracy in metrics["per_action_unit_accuracy"].items():
        print(f"[eval]   {action_unit:<20} {accuracy:.3f}")
    print(f"[eval] mean AU accuracy: {metrics['mean_action_unit_accuracy']:.3f}")
    print(
        f"[eval] pain accuracy   : {metrics['pain_accuracy']:.3f} "
        f"(threshold total >= {PAIN_THRESHOLD_TOTAL}; prototype cut-off)"
    )
    if single_class:
        print(f"[eval]   {notes['pain_accuracy_note']}")
    if metrics["pearson_r"] is None:
        print("[eval] pearson r       : null (undefined for this split)")
        print(f"[eval]   {metrics['pearson_r_note']}")
    else:
        print(f"[eval] pearson r       : {metrics['pearson_r']:.3f}")
    print(f"[eval] total MAE       : {metrics['mae_total_score']:.3f} points (0-10 scale)")
    if synthetic:
        print("[eval] WARNING: synthetic data - these metrics are not real results")
    print(f"[eval] wrote           : {metrics_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
