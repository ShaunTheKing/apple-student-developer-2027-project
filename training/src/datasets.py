"""Dataset, deterministic mouse-level splits, and a synthetic smoke-test set.

Two ideas matter here:

1. A *row* in the label manifest is one face crop, not one mouse. One mouse
   contributes many frames, and those frames look almost identical. If frames
   from the same mouse landed in both training and test, the model could
   memorise that mouse and the reported accuracy would be meaningless. So every
   split function in this file groups by ``mouse_id`` first.
2. The pipeline must be runnable before any real dataset exists. The synthetic
   generator draws crude faces whose parts move with the action-unit scores, so
   a tiny run can prove the code path works end to end.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (
    ACTION_UNITS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_TOTAL_SCORE,
    SCORES_PER_ACTION_UNIT,
)

# Name of the label CSV inside a data directory.
MANIFEST_NAME = "labels.csv"

# Column order of the manifest. Fixed, because the same file is written by data
# prep scripts and read here.
MANIFEST_COLUMNS: tuple[str, ...] = ("image_path", "mouse_id", *ACTION_UNITS)

# A row as a plain dict: {"image_path": str, "mouse_id": str, <au>: int, ...}.
Row = dict[str, Any]


# ---------------------------------------------------------------------------
# Manifest reading / writing
# ---------------------------------------------------------------------------


def read_manifest(manifest_path: str | Path) -> list[Row]:
    """Read and validate the label CSV.

    Relative ``image_path`` values are resolved against the manifest's own
    directory (see :meth:`GrimaceFaceDataset._resolve_path`), so a data folder
    can be moved or copied to Google Drive without rewriting paths.

    Validating here, once, means a typo in a label shows up as a clear error
    before training starts instead of as a confusing tensor shape later.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"label manifest not found: {manifest_path}\n"
            f"Expected columns: {', '.join(MANIFEST_COLUMNS)}"
        )

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in MANIFEST_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(
                f"{manifest_path}: missing column(s): {', '.join(missing)}. "
                f"Required columns: {', '.join(MANIFEST_COLUMNS)}"
            )

        rows: list[Row] = []
        # start=2 so the reported line number matches a text editor (line 1 is
        # the header).
        for line_number, raw in enumerate(reader, start=2):
            mouse_id = (raw["mouse_id"] or "").strip()
            if not mouse_id:
                raise ValueError(f"{manifest_path}:{line_number}: empty mouse_id")

            image_path = (raw["image_path"] or "").strip()
            if not image_path:
                raise ValueError(f"{manifest_path}:{line_number}: empty image_path")

            row: Row = {"image_path": image_path, "mouse_id": mouse_id}
            for action_unit in ACTION_UNITS:
                text = (raw[action_unit] or "").strip()
                try:
                    score = int(text)
                except ValueError:
                    raise ValueError(
                        f"{manifest_path}:{line_number}: {action_unit} must be an "
                        f"integer 0-{SCORES_PER_ACTION_UNIT - 1}, got {text!r}"
                    ) from None
                if not 0 <= score < SCORES_PER_ACTION_UNIT:
                    raise ValueError(
                        f"{manifest_path}:{line_number}: {action_unit}={score} is out "
                        f"of range 0-{SCORES_PER_ACTION_UNIT - 1}"
                    )
                row[action_unit] = score
            rows.append(row)

    if not rows:
        raise ValueError(f"{manifest_path}: no data rows (header only)")

    return rows


def write_manifest(manifest_path: str | Path, rows: Sequence[Row]) -> Path:
    """Write rows back out in :data:`MANIFEST_COLUMNS` order.

    Used by the synthetic generator and, later, by real-data prep scripts that
    turn a dataset's own annotation format into this one.
    """
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_path": row["image_path"],
                    "mouse_id": row["mouse_id"],
                    **{au: int(row[au]) for au in ACTION_UNITS},
                }
            )
    return manifest_path


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def build_transform(image_size: int, train: bool) -> transforms.Compose:
    """Train-time augmentation vs. deterministic val/test preprocessing."""
    if train:
        # Why stronger augmentation: the first Tanaka run hit 0.999 train
        # accuracy while validation collapsed, i.e. it memorised the exact
        # pixels of ~6k near-duplicate video frames. Every random change below
        # is one the label must survive, so the cheapest way to fit the
        # training set becomes "learn the face", not "remember the frame".
        return transforms.Compose(
            [
                # Small head tilts and off-centre faces, like a phone held at a
                # slight angle or a face detector that crops a bit off-centre.
                # Runs *before* the crop so most of the black corners it adds
                # get cropped away instead of appearing in every image.
                transforms.RandomAffine(degrees=15, translate=(0.08, 0.08)),
                # RandomResizedCrop is the workhorse augmentation: it makes the
                # model cope with different crops and zoom levels, which is
                # exactly the variance we get from face detection in the app.
                transforms.RandomResizedCrop(
                    image_size, scale=(0.7, 1.0), ratio=(0.85, 1.18)
                ),
                # The five action units are left/right symmetric (both ears,
                # both whisker pads), so mirroring an image does not change its
                # labels. Free extra variety.
                transforms.RandomHorizontalFlip(p=0.5),
                # Exposure and white balance differ between labs and phone
                # cameras; colour jitter stops the model relying on absolute
                # brightness or a particular cage-light tint. Hue stays small:
                # large hue shifts would turn pink ears/noses unrealistic.
                transforms.ColorJitter(
                    brightness=0.3, contrast=0.3, saturation=0.25, hue=0.04
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                # Blank out a small random rectangle (after Normalize, so the
                # default fill 0 means "average ImageNet colour", not black).
                # Simulates a bar of the cage, a whisker shadow, or a paw over
                # the face, and stops the model leaning on one single patch.
                # Kept small (2-12% of the image) so all five action units are
                # still usually visible and the labels stay true.
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
            ]
        )

    # Resize slightly larger, then centre-crop: the standard ImageNet eval
    # recipe, and the same numbers every time so val/test metrics are
    # comparable across epochs and runs.
    resize_to = int(round(image_size * 1.14))  # 224 -> 255
    return transforms.Compose(
        [
            transforms.Resize(resize_to),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class GrimaceFaceDataset(Dataset):
    """Face crops with five action-unit scores.

    Returns ``(image, targets)`` where ``image`` is a normalised float tensor of
    shape ``(3, image_size, image_size)`` and ``targets`` is an int64 tensor of
    shape ``(5,)`` holding the human scores 0/1/2 in :data:`ACTION_UNITS` order.
    """

    def __init__(
        self,
        rows: Sequence[Row],
        manifest_dir: str | Path,
        *,
        train: bool,
        image_size: int = 224,
    ) -> None:
        if not rows:
            raise ValueError("GrimaceFaceDataset needs at least one row")
        self.rows = list(rows)
        self.manifest_dir = Path(manifest_dir)
        self.image_size = image_size
        self.train = train
        self.transform = build_transform(image_size, train)

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, image_path: str) -> Path:
        """Absolute paths are used as-is; relative ones sit next to the CSV."""
        path = Path(image_path)
        return path if path.is_absolute() else self.manifest_dir / path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        path = self._resolve_path(row["image_path"])
        if not path.is_file():
            raise FileNotFoundError(f"image listed in the manifest is missing: {path}")

        # convert("RGB") also handles greyscale and RGBA sources, so a mixed
        # dataset does not produce a 1-channel or 4-channel tensor by surprise.
        with Image.open(path) as handle:
            image = handle.convert("RGB")

        image_tensor = self.transform(image)
        targets = torch.tensor([row[au] for au in ACTION_UNITS], dtype=torch.long)
        return image_tensor, targets


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def mouse_ids_in(rows: Sequence[Row]) -> list[str]:
    """Sorted, de-duplicated mouse ids. Sorted so results are reproducible."""
    return sorted({row["mouse_id"] for row in rows})


def split_by_mouse_id(
    rows: Sequence[Row],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Row], list[Row], list[Row]]:
    """Split rows into ``(train, val, test)`` by mouse, never by frame.

    The test ratio is whatever is left after train and val. Mice are shuffled
    with a seeded ``random.Random`` and then cut, so the same seed and the same
    manifest always produce the same three sets.

    Small-sample behaviour (a handful of mice):

    * ``>= 3`` mice: every split gets at least one mouse, even if the ratios
      would round it to zero.
    * ``2`` mice: one trains, one is held out for test. A held-out test set is
      worth more than a validation set, because it is the only number we can
      honestly report.
    * ``1`` mouse: it all goes to train, val and test come back empty. No
      honest evaluation is possible from a single animal, and pretending
      otherwise would be worse than an empty split.
    """
    if not rows:
        raise ValueError("split_by_mouse_id needs at least one row")
    if not 0.0 < train_ratio <= 1.0:
        raise ValueError(f"train_ratio must be in (0, 1], got {train_ratio}")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if train_ratio + val_ratio > 1.0:
        raise ValueError(
            f"train_ratio ({train_ratio}) + val_ratio ({val_ratio}) exceeds 1.0"
        )

    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)

    grouped: dict[str, list[Row]] = {}
    for row in rows:
        grouped.setdefault(row["mouse_id"], []).append(row)

    # Sort first, then shuffle: dict/set iteration order must never influence
    # which mice end up in which split.
    mouse_ids = sorted(grouped)
    random.Random(seed).shuffle(mouse_ids)
    total = len(mouse_ids)

    if total >= 3:
        num_val = max(1, round(total * val_ratio))
        num_test = max(1, round(total * test_ratio))
        # Rounding can starve the training split; shrink whichever held-out
        # split is currently larger until at least one mouse is left to train on.
        while total - num_val - num_test < 1:
            if num_val >= num_test:
                num_val -= 1
            else:
                num_test -= 1
        num_train = total - num_val - num_test
    elif total == 2:
        num_train, num_val, num_test = 1, 0, 1
    else:
        num_train, num_val, num_test = 1, 0, 0

    train_ids = mouse_ids[:num_train]
    val_ids = mouse_ids[num_train : num_train + num_val]
    test_ids = mouse_ids[num_train + num_val : num_train + num_val + num_test]

    def collect(ids: Sequence[str]) -> list[Row]:
        # Sort inside each mouse by image path so the output does not depend on
        # the manifest's row order. Same manifest content -> same split, byte for
        # byte, even if the CSV is regenerated in a different order.
        return [
            row
            for mouse_id in ids
            for row in sorted(grouped[mouse_id], key=lambda item: item["image_path"])
        ]

    return collect(train_ids), collect(val_ids), collect(test_ids)


# ---------------------------------------------------------------------------
# Synthetic smoke-test data
# ---------------------------------------------------------------------------


def _draw_synthetic_face(scores: dict[str, int], image_size: int) -> Image.Image:
    """Draw a crude mouse face whose parts move with the action-unit scores.

    Deliberately not photorealistic: the point is a learnable signal, not
    realism. Every part's geometry is a pure function of one score, so if the
    model cannot fit this, something in the pipeline is broken.
    """
    size = image_size

    # Flat grey "cage floor". No per-pixel randomness here, so the only thing
    # that varies between images is the face itself.
    background = np.full((size, size, 3), 118, dtype=np.uint8)
    image = Image.fromarray(background)
    draw = ImageDraw.Draw(image)

    pain = sum(scores.values()) / MAX_TOTAL_SCORE  # 0.0 calm .. 1.0 maximum

    # Head: fur shifts from pale grey to a redder, darker tone as pain rises.
    draw.ellipse(
        (size * 0.18, size * 0.20, size * 0.82, size * 0.86),
        fill=(int(205 - 70 * pain), int(196 - 95 * pain), int(186 - 85 * pain)),
    )

    # Ears: ear_position 0 = upright, 2 = flattened against the head. Flattening
    # drops the ear and widens it.
    ear_drop = 0.02 + 0.06 * scores["ear_position"]
    ear_half_width = 0.028 + 0.010 * scores["ear_position"]
    for centre_x in (0.30, 0.70):
        draw.ellipse(
            (
                size * (centre_x - ear_half_width),
                size * (0.10 + ear_drop),
                size * (centre_x + ear_half_width),
                size * (0.23 + ear_drop),
            ),
            fill=(int(180 - 40 * pain), int(160 - 60 * pain), int(150 - 55 * pain)),
        )

    # Eyes: orbital_tightening 0 = open, 2 = almost a closed slit.
    eye_half_height = 0.028 * (1.0 - 0.45 * scores["orbital_tightening"])
    for centre_x in (0.37, 0.63):
        draw.ellipse(
            (
                size * (centre_x - 0.045),
                size * (0.42 - eye_half_height),
                size * (centre_x + 0.045),
                size * (0.42 + eye_half_height),
            ),
            fill=(30, 28, 28),
        )

    # Nose: nose_bulge 0 = small, 2 = visibly swollen.
    nose_radius = 0.035 + 0.018 * scores["nose_bulge"]
    draw.ellipse(
        (
            size * (0.5 - nose_radius),
            size * (0.63 - nose_radius),
            size * (0.5 + nose_radius),
            size * (0.63 + nose_radius),
        ),
        fill=(70, 45, 45),
    )

    # Cheeks: cheek_bulge widens the two pads beside the nose.
    cheek_radius = 0.030 + 0.016 * scores["cheek_bulge"]
    for centre_x in (0.40, 0.60):
        draw.ellipse(
            (
                size * (centre_x - cheek_radius),
                size * (0.72 - cheek_radius * 0.7),
                size * (centre_x + cheek_radius),
                size * (0.72 + cheek_radius * 0.7),
            ),
            fill=(int(200 - 40 * pain), int(175 - 60 * pain), int(170 - 60 * pain)),
        )

    # Whiskers: whisker_change 0 = long and level, 2 = short and angled back.
    whisker_length = 0.18 * (1.0 - 0.45 * scores["whisker_change"])
    whisker_droop = 0.06 * scores["whisker_change"]
    for side in (-1, 1):
        for offset in (-0.03, 0.0, 0.03):
            start_x = size * 0.5 + side * size * 0.08
            start_y = size * 0.66 + size * offset
            draw.line(
                (
                    start_x,
                    start_y,
                    start_x + side * size * whisker_length,
                    start_y + size * (whisker_droop + offset),
                ),
                fill=(235, 235, 235),
                width=max(1, size // 200),
            )

    return image


def generate_synthetic_dataset(
    out_dir: str | Path,
    num_mice: int = 12,
    frames_per_mouse: int = 5,
    image_size: int = 224,
    seed: int = 42,
) -> Path:
    """Write a tiny fake dataset (PNGs + ``labels.csv``) and return the CSV path.

    Structure::

        <out_dir>/labels.csv
        <out_dir>/images/mouse_00_frame_00.png
        ...

    Each mouse gets a persistent baseline pain level and each frame wobbles by
    at most one point, which mirrors how a real animal behaves and means the
    model cannot get a good score from a single frame.
    """
    if num_mice < 1:
        raise ValueError("num_mice must be >= 1")
    if frames_per_mouse < 1:
        raise ValueError("frames_per_mouse must be >= 1")

    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    # Marker file so training never accidentally logs synthetic data as real
    # if someone re-runs train.py against this folder without --synthetic.
    (out_dir / ".synthetic_dataset").write_text(
        "Generated synthetic smoke-test data. Not real mouse images.\n",
        encoding="utf-8",
    )

    # Seeded numpy generator: same seed -> byte-identical dataset, which makes
    # smoke-test numbers comparable between runs.
    rng = np.random.default_rng(seed)

    rows: list[Row] = []
    for mouse_index in range(num_mice):
        mouse_id = f"mouse_{mouse_index:02d}"
        # One latent severity per mouse, in the 0-2 range of a single AU.
        baseline = int(rng.integers(0, SCORES_PER_ACTION_UNIT))
        for frame_index in range(frames_per_mouse):
            scores = {
                action_unit: int(
                    np.clip(
                        baseline + int(rng.integers(-1, 2)),  # -1, 0 or +1
                        0,
                        SCORES_PER_ACTION_UNIT - 1,
                    )
                )
                for action_unit in ACTION_UNITS
            }
            relative_path = f"images/{mouse_id}_frame_{frame_index:02d}.png"
            _draw_synthetic_face(scores, image_size).save(out_dir / relative_path)
            rows.append({"image_path": relative_path, "mouse_id": mouse_id, **scores})

    return write_manifest(out_dir / MANIFEST_NAME, rows)
