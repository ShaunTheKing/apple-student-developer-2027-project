"""Shared configuration and small helpers for the grimace pipeline.

Why this file exists: training, evaluation, and the later Core ML export all
have to agree on the action-unit order, the score range, and the exact image
normalization. Putting those facts in one place means the export script cannot
silently drift away from what the model was trained on.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Mouse Grimace Scale definition
# ---------------------------------------------------------------------------

# The five Mouse Grimace Scale action units, in the order used by the label CSV,
# by the model heads, and (eventually) by the Swift app. Never reorder these
# without retraining: head i always predicts ACTION_UNITS[i].
ACTION_UNITS: tuple[str, ...] = (
    "orbital_tightening",
    "nose_bulge",
    "cheek_bulge",
    "ear_position",
    "whisker_change",
)

NUM_ACTION_UNITS = len(ACTION_UNITS)  # 5

# Each action unit is scored 0, 1, or 2 by a human rater. Summing the five gives
# the total grimace score, so the model has to learn a 3-way choice five times
# rather than one 11-way choice.
SCORES_PER_ACTION_UNIT = 3
MAX_SCORE_PER_AU = SCORES_PER_ACTION_UNIT - 1  # 2
MAX_TOTAL_SCORE = NUM_ACTION_UNITS * MAX_SCORE_PER_AU  # 10

# Binary "pain / no pain" cut used only for a headline accuracy number.
# TODO(verify): pick a literature-backed cut-off once the training dataset is
# finalized; 3 is a prototype heuristic here, not a clinically validated
# threshold. The app must present it as an estimate for a human to check,
# never as a diagnosis.
PAIN_THRESHOLD_TOTAL = 3

# ---------------------------------------------------------------------------
# Image normalization
# ---------------------------------------------------------------------------

# ImageNet channel statistics. We normalize with these because the backbone was
# pretrained on ImageNet; matching its expected input keeps those pretrained
# features useful instead of fighting them.
#
# training/export/export_coreml.py must import these same numbers so the phone
# feeds the model exactly the distribution it was trained on. If you ever change
# them, retrain and re-export together.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Everything needed to reproduce a run.

    Stored inside every checkpoint, so evaluation never has to guess which
    backbone, image size, or label layout was used.
    """

    # mobilenetv3_small_100 is ~1.0M parameters. Small on purpose: the 8-bit
    # Core ML export has to stay a few MB so the whole app ZIP fits the
    # Swift Student Challenge size budget.
    backbone: str = "mobilenetv3_small_100"
    image_size: int = 224  # square face crops, in pixels
    num_classes_per_au: int = SCORES_PER_ACTION_UNIT  # 3 logits per head: 0/1/2
    seed: int = 42
    batch_size: int = 16
    epochs: int = 3
    lr: float = 1e-3
    # Split by *mouse*, not by frame. Frames from one mouse are highly
    # correlated, so a random frame split would leak the answer into the test
    # set and make the reported accuracy look far better than it is.
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    # ImageNet weights need a one-time download. Set False for offline runs
    # (the synthetic smoke test always does this).
    pretrained: bool = True

    # --- Regularisation / optimisation (added after the first Tanaka run) ---
    # That run peaked at epoch 3 and then memorised the training set (train AU
    # acc 0.999 while val loss climbed from 0.09 to 1-2.8). Each knob below
    # attacks that from a different side.
    #
    # Every new field has a default, so a checkpoint saved *before* these
    # fields existed still loads: TrainConfig.from_dict fills in the defaults.
    #
    # AdamW weight decay: gently pulls weights toward zero every step, so the
    # network prefers simple solutions over memorising individual frames.
    weight_decay: float = 0.02
    # Label smoothing: train against 95% "correct class" + 5% spread over the
    # others instead of a hard 100%. Human grimace scores are noisy (raters
    # disagree by a point all the time), so demanding total certainty teaches
    # the model to be confidently wrong. Training loss only; val loss is plain.
    label_smoothing: float = 0.05
    # Gradient clipping: if one bad batch produces a huge gradient, scale it
    # down to this norm instead of letting it throw the weights off a cliff.
    grad_clip_norm: float = 1.0
    # Early stopping: stop after this many epochs with no validation
    # improvement. 0 disables it. best.pt is always the best epoch anyway;
    # this just stops wasting Colab GPU time once the model starts overfitting.
    patience: int = 5
    # Dropout before each action-unit head. GrimaceNet already used 0.2 before
    # this field existed, so 0.2 is also the honest default for old checkpoints.
    # (Dropout has no weights, so it never affects loading a state_dict.)
    dropout: float = 0.2
    # Learning-rate schedule: linear warmup for this many epochs (only used
    # when epochs >= 3), then cosine decay down to lr * min_lr_ratio.
    warmup_epochs: int = 1
    min_lr_ratio: float = 0.01

    def __post_init__(self) -> None:
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total_ratio:.6f}"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.patience < 0:
            raise ValueError(f"patience must be >= 0 (0 disables), got {self.patience}")

    def to_dict(self) -> dict[str, Any]:
        """Plain-Python copy, safe for json.dump and torch.save."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        """Rebuild a config from a checkpoint, tolerating schema drift.

        * Missing keys (an older checkpoint) fall back to the dataclass defaults.
        * Unknown keys (a checkpoint from a newer version of this file) are
          dropped instead of crashing with "unexpected keyword argument".

        Use this instead of ``TrainConfig(**checkpoint["config"])``.
        """
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


# ---------------------------------------------------------------------------
# Reproducibility and device selection
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Seed every random source that can affect a training run.

    Torch's weight init, the DataLoader shuffle, the train/val/test split, and
    the synthetic data generator all draw from different RNGs, so all of them
    have to be seeded for a run to be repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # no-op without CUDA

    # Deterministic cuDNN kernels. Costs a little throughput, but a competition
    # entry is judged on reproducible numbers, not on 5% more epochs per hour.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Only takes effect for processes started after this point; setting it here
    # means any child process (DataLoader workers, Colab subprocesses) inherits it.
    os.environ["PYTHONHASHSEED"] = str(seed)


def select_device() -> torch.device:
    """Best available device: CUDA (Colab/Linux) -> Apple MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    # Apple Silicon GPU. A handful of ops still fall back to CPU on MPS, but for
    # a MobileNet-sized model it is still much faster than CPU-only training.
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def jsonable(value: Any) -> Any:
    """Make a metrics payload safe for ``json.dump``.

    Two problems this solves:

    * numpy scalars (``np.float32(0.5)``) are not JSON serializable;
    * NaN and infinity serialize as bare ``NaN``/``Infinity``, which is not
      valid JSON and will make strict parsers (including Swift's
      ``JSONDecoder``) throw. Those become ``null`` instead.
    """
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    """Write a metrics payload as readable, strictly valid JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path
