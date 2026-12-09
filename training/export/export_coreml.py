"""Convert a trained grimace checkpoint into a Core ML ``.mlpackage``.

Run from the repository root (needs ``training/export/requirements.txt``):

    python -m training.export.export_coreml \\
        --checkpoint training/runs/grimace/best.pt \\
        --output training/export/GrimaceNet.mlpackage

Copy the resulting ``.mlpackage`` into ``app/Models/`` afterwards. This script
never writes into ``app/`` itself, so exporting and committing stay separate,
reviewable steps.

What the phone gets
-------------------
* one image input, ``image``: a 224x224 RGB image (any Core ML-friendly format),
* one output, ``action_unit_logits``: shape ``(1, 5, 3)`` - for each of the five
  Mouse Grimace Scale action units, three logits for the scores 0, 1 and 2.

The app is responsible for ``softmax`` + ``argmax`` (or the expected-value sum)
and for the 0-10 total. Keeping raw logits means the phone can compute both the
integer decision and the soft expected score without a second model.

Preprocessing has to match training exactly
-------------------------------------------
Training normalizes each crop with ``(x / 255 - IMAGENET_MEAN) / IMAGENET_STD``
(see ``training/src/config.py`` and ``training/src/datasets.py``). If the phone
feeds the model something slightly different, accuracy drops quietly and nobody
notices. The awkward part: Core ML's ``ct.ImageType`` preprocessing is
``x * scale + bias`` with a single scalar ``scale`` for all channels, and
``IMAGENET_STD`` is (0.229, 0.224, 0.225) - three different divisors that no
single scalar can express. ``CoreMLExportWrapper`` below solves that by keeping
the per-channel math inside the traced graph. The long comment there explains it.

Size budget
-----------
AGENTS.md caps a single model at 30 MB, and the whole app ZIP at 500 MB, with an
internal goal of a small app overall. This script prints the real on-disk size of
the ``.mlpackage`` and flags it against a 5 MB working target and the 30 MB hard
cap. It reports; it never invents numbers.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from training.src.config import (
    ACTION_UNITS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_ACTION_UNITS,
    SCORES_PER_ACTION_UNIT,
    TrainConfig,
)
from training.src.models import build_model

# coremltools is optional at import time so that a plain ``python -m py_compile``
# or a training-only environment can still load this module. main() turns a
# missing install into a readable message instead of a bare ImportError.
try:  # pragma: no cover - depends on the environment
    import coremltools as ct
    from coremltools.optimize.coreml import (
        OpLinearQuantizerConfig,
        OpPalettizerConfig,
        OptimizationConfig,
        linear_quantize_weights,
        palettize_weights,
    )

    _COREMLTOOLS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover - depends on the environment
    ct = None  # type: ignore[assignment]
    _COREMLTOOLS_IMPORT_ERROR = exc


# Working target for one model, chosen so the whole app ZIP stays comfortably
# inside the Swift Student Challenge budget. Not a rule from AGENTS.md.
SIZE_TARGET_MB = 5.0
# Hard cap from AGENTS.md section 4: "target < 30 MB per model".
SIZE_HARD_CAP_MB = 30.0

DEFAULT_MIN_IOS = 17
# iOS 16 is the oldest target supported here (supports mlprogram and 1/2/4/6/8-bit
# LUT palettization). iOS 17 is the default deployment target.
SUPPORTED_MIN_IOS = (16, 17, 18)

IMAGE_INPUT_NAME = "image"
LOGITS_OUTPUT_NAME = "action_unit_logits"


# ---------------------------------------------------------------------------
# The export wrapper: why the normalization lives inside the model
# ---------------------------------------------------------------------------


class CoreMLExportWrapper(nn.Module):
    """``GrimaceNet`` plus the ImageNet normalization, fused into one graph.

    Why this class exists
    ---------------------
    The model must receive a *plain* RGB image and internally turn it into the
    same tensor training saw::

        x_norm = (x / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

    Core ML image preprocessing can only do ``x * scale + bias``. ``bias`` may be
    one value per channel, but ``scale`` is a single scalar. Our ``IMAGENET_STD``
    is ``(0.229, 0.224, 0.225)`` - three different divisors - so no single scalar
    can reproduce the division. Using ``scale=1/255`` alone would leave the data
    off by up to ~4x per channel, and the predictions would be garbage in a way
    that looks like "the model got worse on device", which is very hard to debug.

    Two ways to fix it:

    1. Fold ``1/std`` into the first convolution's weights. Correct, but only if
       the backbone truly starts with a single conv, and it hides the
       normalization somewhere nobody looks.
    2. Keep the per-channel math in the traced graph (this class), and let Core
       ML do only the uniform, cheap part: ``scale = 1/255`` turns 0-255 bytes
       into 0-1 floats, then this wrapper subtracts the mean and divides by std
       with ordinary tensor ops.

    Option 2 is used: it is exact, it is readable, and it does not care what the
    backbone looks like inside. The cost is one elementwise op per inference,
    which is nothing next to a MobileNet forward pass.

    Contract
    --------
    Input:  float32 ``(1, 3, H, W)`` in ``[0, 1]``, RGB channel order.
    Output: logits ``(1, 5, 3)``.
    """

    def __init__(
        self,
        model: nn.Module,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.model = model

        # Buffers, not plain attributes: torch.jit.trace bakes them into the
        # graph as constants, so the .mlpackage carries the numbers with it and
        # cannot drift from the checkpoint it was built from.
        #
        # Shape (1, 3, 1, 1) so broadcasting lines the three values up with the
        # channel axis of an (N, 3, H, W) image.
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(dtype=images.dtype)
        std = self.std.to(dtype=images.dtype)
        return self.model((images - mean) / std)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint safely and check it is one of ours.

    ``weights_only=True`` means torch refuses to unpickle arbitrary Python
    objects. That matters because a checkpoint is a file, and a file can be
    swapped. ``training/src/train.py`` deliberately stores only plain types and
    tensors so this strict load works.
    """
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise SystemExit(
            f"{path} is not a grimace checkpoint (missing 'config'). "
            "Produce one with: python -m training.src.train --synthetic"
        )
    if "model_state_dict" not in checkpoint:
        raise SystemExit(f"{path} is not a grimace checkpoint (missing 'model_state_dict')")

    return checkpoint


def resolve_preprocessing(
    checkpoint: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the (mean, std) the checkpoint was actually trained with.

    The checkpoint records these, so it is the source of truth. We only warn if
    they disagree with ``training/src/config.py``: a mismatch means someone
    changed the constants without retraining, and the honest fix is to retrain
    and re-export together rather than to paper over it here.
    """
    mean = tuple(float(v) for v in checkpoint.get("imagenet_mean", IMAGENET_MEAN))
    std = tuple(float(v) for v in checkpoint.get("imagenet_std", IMAGENET_STD))

    if len(mean) != 3 or len(std) != 3:
        raise SystemExit(
            f"expected 3-channel ImageNet statistics, got mean={mean} std={std}"
        )
    if any(abs(value) < 1e-8 for value in std):
        raise SystemExit(f"IMAGENET_STD contains a zero: {std}")

    for name, stored, current in (
        ("mean", mean, IMAGENET_MEAN),
        ("std", std, IMAGENET_STD),
    ):
        if any(abs(a - b) > 1e-6 for a, b in zip(stored, current)):
            print(
                f"[warn] checkpoint ImageNet {name} {stored} differs from "
                f"training/src/config.py {tuple(current)}. Exporting with the "
                "checkpoint values, because that is what the weights were trained "
                "on. Retrain and re-export together to get them back in sync."
            )

    return mean, std


# ---------------------------------------------------------------------------
# Model reconstruction
# ---------------------------------------------------------------------------


def build_export_wrapper(
    checkpoint: dict[str, Any],
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[CoreMLExportWrapper, TrainConfig, bool]:
    """Rebuild the trained model in eval mode and wrap it for export.

    ``pretrained=False`` is essential: we are loading our own weights, so the
    export must never touch the network or download ImageNet weights.
    """
    config = TrainConfig.from_dict(checkpoint["config"])

    model = build_model(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    # eval() turns off dropout and freezes BatchNorm running statistics. Leaving
    # training mode on would give a different, worse answer on the phone.
    model.eval()

    wrapper = CoreMLExportWrapper(model, mean=mean, std=std)
    wrapper.eval()

    synthetic = bool(checkpoint.get("synthetic", False))
    return wrapper, config, synthetic


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def resolve_deployment_target(min_ios: int) -> Any:
    """Map ``--min-ios 17`` onto a ``coremltools`` target enum."""
    if min_ios not in SUPPORTED_MIN_IOS:
        raise SystemExit(
            f"--min-ios must be one of {SUPPORTED_MIN_IOS}, got {min_ios}"
        )

    target = getattr(ct.target, f"iOS{min_ios}", None)
    if target is None:
        raise SystemExit(
            f"this coremltools build does not know about iOS {min_ios}; "
            "upgrade coremltools or pick a lower --min-ios"
        )
    return target


def convert_to_mlprogram(
    wrapper: CoreMLExportWrapper,
    image_size: int,
    min_ios: int,
) -> Any:
    """Trace the wrapper and convert it to an mlprogram.

    Why trace instead of scripting? The graph is straight-line tensor math with
    no data-dependent control flow, so tracing is enough, and it produces the
    simplest possible Core ML graph.
    """
    example = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, strict=False)

    input_type = ct.ImageType(
        name=IMAGE_INPUT_NAME,
        shape=(1, 3, image_size, image_size),
        # 0-255 bytes -> 0-1 floats. The per-channel (x - mean) / std happens
        # inside the graph; see CoreMLExportWrapper for why it cannot happen here.
        scale=1.0 / 255.0,
        bias=[0.0, 0.0, 0.0],
        color_layout=ct.colorlayout.RGB,
    )

    # coremltools infers output shape from the traced graph and rejects a
    # ``shape`` argument on TensorType outputs. The (1, 5, 3) contract is
    # documented in output_description and checked in --verify.
    output_type = ct.TensorType(name=LOGITS_OUTPUT_NAME)

    return ct.convert(
        traced,
        inputs=[input_type],
        outputs=[output_type],
        convert_to="mlprogram",
        minimum_deployment_target=resolve_deployment_target(min_ios),
    )


def compress_weights(model: Any, bits: int) -> tuple[Any, str]:
    """Shrink the weights. Returns the new model and a human-readable label.

    Why three options? They are three different points on the size/accuracy
    curve, and the competition deadline makes it worth having a fallback ready:

    * 16 - no compression. mlprogram stores FP16 by default, so this is the
      baseline. Use it to check whether compression hurt accuracy.
    * 8  - 8-bit linear quantization. The default: roughly a 2x weight
      reduction, well understood, minimal accuracy risk.
    * 6  - 6-bit k-means palettization (LUT-based, supported since iOS 16).
      Smaller still, with slightly higher accuracy risk. Keep it as a lever if
      the app ZIP gets tight.

    Note on ``weight_threshold``: coremltools leaves weights below this size
    uncompressed by default (2048 elements). Many depthwise conv kernels are
    smaller than that, so the saving here can be smaller than the headline 2x.
    The printed size is the real number; trust it over the estimate.
    """
    if bits == 16:
        return model, "none (FP16 mlprogram default)"

    if bits == 8:
        config = OptimizationConfig(
            global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        )
        return linear_quantize_weights(model, config), "8-bit linear symmetric weights"

    if bits == 6:
        config = OptimizationConfig(
            global_config=OpPalettizerConfig(mode="kmeans", nbits=6)
        )
        return palettize_weights(model, config), "6-bit k-means palettized weights"

    raise SystemExit(f"unsupported --bits {bits}; choose 8, 6 or 16")


# ---------------------------------------------------------------------------
# Metadata and size reporting
# ---------------------------------------------------------------------------


def attach_metadata(
    model: Any,
    config: TrainConfig,
    action_units: Sequence[str],
    mean: Sequence[float],
    std: Sequence[float],
    synthetic: bool,
    bits: int,
) -> None:
    """Describe the model inside the .mlpackage itself.

    The Swift side and Xcode's model viewer both read this, so the contract
    (action-unit order, image size, normalization) travels with the file instead
    of living only in this script. Core ML metadata values must be strings.
    """
    model.short_description = (
        "Mouse Grimace Scale scorer: five 3-way action-unit heads, "
        "scores 0-10 in total. First-pass estimate for a human to check, "
        "not a diagnosis."
    )
    model.input_description[IMAGE_INPUT_NAME] = (
        f"Square RGB mouse face crop, {config.image_size}x{config.image_size} px. "
        f"Normalization is built in: (x/255 - {list(mean)}) / {list(std)}."
    )
    model.output_description[LOGITS_OUTPUT_NAME] = (
        "Raw logits (1, 5, 3): for each action unit, one logit per score 0/1/2. "
        f"Action units in order: {', '.join(action_units)}. "
        "Apply softmax on the last axis; the app sums per-unit scores for 0-10."
    )

    model.user_defined_metadata["action_units"] = ",".join(action_units)
    model.user_defined_metadata["backbone"] = str(config.backbone)
    model.user_defined_metadata["image_size"] = str(config.image_size)
    model.user_defined_metadata["imagenet_mean"] = ",".join(str(v) for v in mean)
    model.user_defined_metadata["imagenet_std"] = ",".join(str(v) for v in std)
    # "synthetic" means the weights came from the fake-data smoke test, so any
    # accuracy number from this model is meaningless. Never ship one by accident.
    model.user_defined_metadata["synthetic"] = "true" if synthetic else "false"
    model.user_defined_metadata["compression_bits"] = str(bits)


def directory_size_mb(path: Path) -> float:
    """Total on-disk size of a file or a directory tree, in decimal MB (10^6 bytes).

    Uses decimal MB (1,000,000 bytes) to match macOS Finder and Apple's
    submission size reporting. An ``.mlpackage`` is a directory, so
    ``path.stat().st_size`` would report a useless number; walk it instead.
    """
    if path.is_file():
        total = path.stat().st_size
    else:
        total = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return total / 1_000_000


def report_size(size_mb: float) -> bool:
    """Print the size verdict. Returns False if the hard cap is exceeded."""
    print(f"[size] {size_mb:.2f} MB")

    if size_mb <= SIZE_TARGET_MB:
        print(f"[size] within the {SIZE_TARGET_MB:.1f} MB working target")
        return True

    if size_mb <= SIZE_HARD_CAP_MB:
        print(
            f"[size] over the {SIZE_TARGET_MB:.1f} MB working target but under the "
            f"{SIZE_HARD_CAP_MB:.1f} MB hard cap. Consider --bits 6 if the app ZIP "
            "gets tight."
        )
        return True

    print(
        f"[size] FAILS the {SIZE_HARD_CAP_MB:.1f} MB hard cap from AGENTS.md. "
        "Try --bits 6, a smaller backbone, or fewer input pixels."
    )
    return False


# ---------------------------------------------------------------------------
# Optional numerical check
# ---------------------------------------------------------------------------


def verify_against_torch(
    mlpackage_path: Path,
    wrapper: CoreMLExportWrapper,
    image_size: int,
    bits: int = 8,
    seed: int = 0,
) -> bool:
    """Run one dummy image through PyTorch and Core ML, compare the logits.

    Core ML prediction only works on macOS. On non-macOS hosts this reports
    "skipped" and returns True. On macOS, real runtime/schema errors fail the
    verification rather than being silently skipped.

    Tolerance scales with compression bits: FP16 should match closely, whereas
    8-bit quantization and 6-bit palettization introduce larger logit drift on
    random noise inputs.
    """
    if sys.platform != "darwin":
        print("[verify] skipped: Core ML prediction requires macOS")
        return True

    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        print(f"[verify] skipped: {exc}")
        return True

    # A fixed random image, so a repeat run compares the same thing.
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(image_size, image_size, 3), dtype=np.uint8)

    # PyTorch path: uint8 HWC -> float [0,1] CHW, exactly what the wrapper
    # expects (the wrapper does the mean/std part itself).
    tensor = torch.from_numpy(pixels).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.no_grad():
        torch_logits = wrapper(tensor).numpy()

    # Core ML path: hand it the same image; Core ML applies scale=1/255 and
    # then the traced normalization.
    mlmodel = ct.models.MLModel(str(mlpackage_path))
    prediction = mlmodel.predict({IMAGE_INPUT_NAME: Image.fromarray(pixels)})
    if LOGITS_OUTPUT_NAME not in prediction:
        print(
            f"[verify] FAILED: expected output '{LOGITS_OUTPUT_NAME}', "
            f"got keys {sorted(prediction.keys())}"
        )
        return False
    coreml_logits = np.asarray(prediction[LOGITS_OUTPUT_NAME])

    if coreml_logits.shape != torch_logits.shape:
        print(
            f"[verify] FAILED: shape mismatch, torch {torch_logits.shape} vs "
            f"Core ML {coreml_logits.shape}"
        )
        return False

    tolerance = {16: 0.05, 8: 0.35, 6: 0.50}.get(bits, 0.35)
    max_diff = float(np.max(np.abs(coreml_logits - torch_logits)))
    print(f"[verify] max abs logit difference: {max_diff:.6f} (limit {tolerance:.2f})")
    if max_diff > tolerance:
        print(
            "[verify] FAILED: difference exceeds tolerance. Check that preprocessing "
            "matches training (see CoreMLExportWrapper)."
        )
        return False
    print("[verify] exported model matches PyTorch within tolerance")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a trained grimace checkpoint to a Core ML .mlpackage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a best.pt written by training/src/train.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .mlpackage path (a directory; the suffix is added if missing).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=(8, 6, 16),
        default=8,
        help="Weight compression: 8 = linear int8 (default), 6 = 6-bit palettization, "
        "16 = uncompressed FP16 baseline.",
    )
    parser.add_argument(
        "--min-ios",
        type=int,
        default=DEFAULT_MIN_IOS,
        choices=SUPPORTED_MIN_IOS,
        help="Minimum iOS deployment target for the mlprogram.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run one dummy image through PyTorch and the exported model and compare "
        "(macOS only; silently skipped elsewhere).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if ct is None:
        raise SystemExit(
            "coremltools is not installed.\n"
            f"  ({_COREMLTOOLS_IMPORT_ERROR})\n"
            "Install the export-only dependencies:\n"
            "  pip install -r training/export/requirements.txt"
        )

    output: Path = args.output
    if not output.name:
        raise SystemExit(f"Invalid --output path: {output}")
    if output.suffix != ".mlpackage":
        output = output.with_name(output.name + ".mlpackage")

    if output.exists() and not args.force:
        raise SystemExit(
            f"{output} already exists. Delete it or pass --force to overwrite."
        )

    print(f"[load] checkpoint {args.checkpoint}")
    checkpoint = load_checkpoint(args.checkpoint)
    mean, std = resolve_preprocessing(checkpoint)

    wrapper, config, synthetic = build_export_wrapper(checkpoint, mean, std)
    action_units = tuple(checkpoint.get("action_units", ACTION_UNITS))
    parameter_count = sum(p.numel() for p in wrapper.model.parameters())

    print(
        f"[model] {config.backbone} + {len(action_units)} heads, "
        f"{parameter_count:,} parameters, image {config.image_size}x{config.image_size}"
    )
    print(f"[model] normalization mean={list(mean)} std={list(std)}")
    if synthetic:
        print(
            "[warn] this checkpoint is marked synthetic (trained on fake data). "
            "The export works, but its predictions mean nothing. Do not ship it."
        )

    print(f"[convert] mlprogram, minimum iOS {args.min_ios}")
    mlmodel = convert_to_mlprogram(wrapper, config.image_size, args.min_ios)

    mlmodel, compression_label = compress_weights(mlmodel, args.bits)
    print(f"[compress] {compression_label}")

    attach_metadata(
        mlmodel,
        config=config,
        action_units=action_units,
        mean=mean,
        std=std,
        synthetic=synthetic,
        bits=args.bits,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Save to a temporary sibling path first so a failed conversion or save
    # never destroys a previously working .mlpackage when --force is used.
    staging = output.with_name(f".{output.stem}.tmp.mlpackage")
    if staging.exists():
        shutil.rmtree(staging) if staging.is_dir() else staging.unlink()
    mlmodel.save(str(staging))
    if output.exists():
        shutil.rmtree(output) if output.is_dir() else output.unlink()
    staging.rename(output)
    print(f"[save] {output}")

    size_mb = directory_size_mb(output)
    within_cap = report_size(size_mb)

    verify_ok = True
    if args.verify:
        verify_ok = verify_against_torch(
            output, wrapper, config.image_size, bits=args.bits
        )

    print(
        "[done] copy the .mlpackage into app/Models/ and update CREDITS.md if the "
        "source dataset or backbone changed."
    )

    return 0 if (within_cap and verify_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
