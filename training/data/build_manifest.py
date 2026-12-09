#!/usr/bin/env python3
"""Build and validate the canonical ``labels.csv`` manifest for training.

``training/src/datasets.py`` is the consumer of this file, and its contract is
fixed, so this script produces exactly that contract:

    image_path,mouse_id,orbital_tightening,nose_bulge,cheek_bulge,ear_position,whisker_change

* one row per face-crop image;
* every action-unit (AU) score is an integer 0, 1 or 2 (human Mouse Grimace
  Scale scoring; the five sum to the 0-10 total);
* ``mouse_id`` is never blank -- splits are made *by mouse*, because frames
  from one animal are near-duplicates and a frame-level split would leak the
  answer into the test set;
* relative ``image_path`` values are resolved against the manifest's own
  directory by ``datasets.py``, so this script writes paths relative to the
  output manifest's directory. That keeps a data folder movable (e.g. copied
  to Google Drive) without rewriting paths.

Three modes (subcommands):

``csv``       Adapt an arbitrary source CSV (PainFace-style per-AU scores,
              say) into canonical ``labels.csv``. Column names in the source
              rarely match ours, so every column is configurable.
``tanaka``    Scan an extracted Tanaka directory (``Neutral/``, ``Painful/``,
              optional ``Tickling/``) and write a manifest. READ THE WARNING
              this mode prints: Tanaka labels are 3-class emotional conditions,
              *not* human per-AU MGS scores, so the AU columns are a crude
              binary proxy encoding -- never report them as real MGS scores.
``validate``  Check an existing ``labels.csv``: required columns, image files
              present, AU values valid, mouse_ids present, plus counts and
              per-AU histograms.

Standard library only, so the script runs anywhere Python 3 runs.

Examples (run from the repository root)::

    python3 training/data/build_manifest.py csv \
        --source-csv training/data/painface/raw/labels_source.csv \
        --images-dir training/data/painface/raw \
        --out-manifest training/data/painface/labels.csv

    python3 training/data/build_manifest.py tanaka \
        --images-dir training/data/tanaka/raw/<extracted> \
        --out-manifest training/data/tanaka/labels.csv \
        --mouse-id-regex 'mouse[_-]?([0-9]+)'

    python3 training/data/build_manifest.py validate \
        --manifest training/data/tanaka/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# The canonical manifest contract (mirrors training/src/datasets.py)
# ---------------------------------------------------------------------------

ACTION_UNITS: tuple[str, ...] = (
    "orbital_tightening",
    "nose_bulge",
    "cheek_bulge",
    "ear_position",
    "whisker_change",
)
MANIFEST_COLUMNS: tuple[str, ...] = ("image_path", "mouse_id", *ACTION_UNITS)

# Image suffixes recognised when scanning a directory tree in tanaka mode.
# Lower-cased comparison, so .JPG and .jpg both count.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def relative_path(target: Path, start: Path) -> Path:
    """Path of ``target`` relative to ``start`` (both made absolute first).

    ``Path.relative_to`` only works when target is *inside* start, but a
    manifest in ``training/data/painface/`` legitimately points at images in
    ``training/data/painface/raw/images/...`` and possibly at ``../`` places.
    Computing the common prefix by hand handles ``..`` segments, which is what
    ``os.path.relpath`` would do -- without needing to import os here.
    """
    target_parts = target.resolve().parts
    start_parts = start.resolve().parts
    common = 0
    for target_part, start_part in zip(target_parts, start_parts):
        if target_part != start_part:
            break
        common += 1
    rel_parts = [".."] * (len(start_parts) - common) + list(target_parts[common:])
    return Path(*rel_parts) if rel_parts else Path(".")


def parse_score_lenient(text: str) -> int | None:
    """Parse an AU score from a *source* CSV, or return None if invalid.

    Source CSVs exported from spreadsheets often write ``1.0`` instead of
    ``1``. The canonical manifest must contain plain integers (that is what
    ``datasets.py`` accepts), so csv mode forgivingly accepts an integral
    float string and rewrites it as an integer. Anything non-integral or
    outside 0-2 is rejected (None) -- a score of 1.5 or 3 is a data problem
    Shaun needs to hear about, not something to silently round.
    """
    text = (text or "").strip()
    try:
        value = int(text)
    except ValueError:
        try:
            as_float = float(text)
        except ValueError:
            return None
        if not as_float.is_integer():
            return None
        value = int(as_float)
    return value if 0 <= value <= 2 else None


def parse_score_strict(text: str) -> int | None:
    """Parse an AU score the way ``datasets.py`` does: strict ``int()``, 0-2.

    Validate mode uses this deliberately: it must be at least as strict as the
    training loader, otherwise "validate passed" could still mean "training
    crashes on row 1".
    """
    try:
        value = int((text or "").strip())
    except ValueError:
        return None
    return value if 0 <= value <= 2 else None


def write_manifest(out_path: Path, rows: list[dict]) -> Path:
    """Write rows in canonical column order, creating parent folders."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in MANIFEST_COLUMNS})
    return out_path


def extract_mouse_id(pattern: re.Pattern[str] | None, *texts: str) -> str | None:
    """Extract a mouse_id using a user regex, searching each text in order.

    If the pattern has a capturing group, group 1 is the mouse_id (e.g.
    ``mouse[_-]?([0-9]+)`` -> ``7``); otherwise the whole match is used. This
    flexibility exists because Tanaka filenames encode mouse identity in
    undocumented ways -- making the extraction explicit and recorded is far
    better than guessing silently.
    """
    if pattern is None:
        return None
    for text in texts:
        if not text:
            continue
        match = pattern.search(text)
        if match:
            value = match.group(1) if match.groups() else match.group(0)
            value = (value or "").strip()
            if value:
                return value
    return None


def resolve_source_image(raw: str, images_dir: Path, source_dir: Path) -> Path | None:
    """Find the actual image file for a source-CSV ``image_path`` cell.

    Candidate order (first existing file wins), because real datasets are
    inconsistent about what their paths are relative to:

    1. the path as given, if absolute;
    2. ``--images-dir`` + path (the documented, preferred interpretation);
    3. the source CSV's own directory + path (common when a CSV sits inside
       the extracted archive next to its images);
    4. the path relative to the current working directory.

    Returning None (missing everywhere) is reported as an error by the caller
    with the source line number, rather than writing a manifest that would
    only fail later inside training.
    """
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for base in (images_dir, source_dir, Path.cwd()):
        resolved = base / candidate
        if resolved.is_file():
            return resolved
    return None


# ---------------------------------------------------------------------------
# Mode: csv -- adapt an arbitrary source CSV into canonical labels.csv
# ---------------------------------------------------------------------------


def run_csv_mode(args: argparse.Namespace) -> int:
    source_csv = Path(args.source_csv)
    images_dir = Path(args.images_dir)
    out_manifest = Path(args.out_manifest)
    # Canonical AU -> source column name, per the --*-col flags.
    au_columns = {
        "orbital_tightening": args.orbital_col,
        "nose_bulge": args.nose_col,
        "cheek_bulge": args.cheek_col,
        "ear_position": args.ear_col,
        "whisker_change": args.whisker_col,
    }
    mouse_pattern = (
        re.compile(args.mouse_id_regex) if args.mouse_id_regex else None
    )

    if not source_csv.is_file():
        print(f"ERROR: source CSV not found: {source_csv}", file=sys.stderr)
        return 1
    if not images_dir.is_dir():
        print(
            f"ERROR: --images-dir is not a directory: {images_dir} "
            f"(pass the folder the source CSV's image paths are relative to)",
            file=sys.stderr,
        )
        return 1

    errors: list[str] = []
    rows: list[dict] = []

    with source_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        required_source = [args.image_col, args.mouse_col, *au_columns.values()]
        missing_columns = [c for c in required_source if c not in fieldnames]
        if missing_columns:
            print(
                f"ERROR: {source_csv}: source CSV is missing column(s): "
                f"{', '.join(missing_columns)}. Columns present: "
                f"{', '.join(fieldnames) or '(none)'}",
                file=sys.stderr,
            )
            return 1

        # start=2 so line numbers match a text editor (line 1 is the header).
        for line_number, raw in enumerate(reader, start=2):
            row_errors: list[str] = []

            raw_image = (raw.get(args.image_col) or "").strip()
            raw_mouse = (raw.get(args.mouse_col) or "").strip()

            # mouse_id: prefer the explicit mouse column; --mouse-id-regex can
            # carve an id out of that value or out of the image path when the
            # source has no clean id column.
            mouse_id = extract_mouse_id(mouse_pattern, raw_mouse, raw_image) or raw_mouse
            if not mouse_id:
                row_errors.append("empty mouse_id (mouse column blank and regex matched nothing)")

            image_path: Path | None = None
            if not raw_image:
                row_errors.append(f"empty {args.image_col}")
            else:
                image_path = resolve_source_image(raw_image, images_dir, source_csv.parent)
                if image_path is None:
                    row_errors.append(
                        f"image not found: {raw_image!r} (looked under --images-dir "
                        f"{images_dir}, the source CSV's directory, and the cwd)"
                    )

            scores: dict[str, int] = {}
            for au, column in au_columns.items():
                score = parse_score_lenient(raw.get(column) or "")
                if score is None:
                    row_errors.append(
                        f"{au} (source column {column!r}) must be an integer "
                        f"0, 1 or 2, got {(raw.get(column) or '')!r}"
                    )
                else:
                    scores[au] = score

            if row_errors:
                errors.extend(f"{source_csv}:{line_number}: {msg}" for msg in row_errors)
                continue

            assert image_path is not None  # for type checkers; errors handled above
            rows.append(
                {
                    # Canonical form: relative to the manifest's own folder,
                    # which is exactly how datasets.py resolves it later.
                    "image_path": relative_path(image_path, out_manifest.parent).as_posix(),
                    "mouse_id": mouse_id,
                    **scores,
                }
            )

    if errors:
        # Write nothing on failure: a half-valid manifest looks identical to a
        # good one in a file listing, and datasets.py would trust it.
        print("ERROR: source CSV could not be adapted; no manifest written:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    if not rows:
        print(f"ERROR: {source_csv}: no data rows (header only)", file=sys.stderr)
        return 1

    write_manifest(out_manifest, rows)
    mice = sorted({row["mouse_id"] for row in rows})
    print(f"wrote {len(rows)} row(s) for {len(mice)} unique mouse(s) -> {out_manifest}")
    if len(mice) < 3:
        print(
            f"WARNING: only {len(mice)} unique mouse_id(s); mouse-level "
            f"train/val/test splitting needs at least 3 mice to hold out "
            f"validation and test animals.",
            file=sys.stderr,
        )
    return 0


# ---------------------------------------------------------------------------
# Mode: tanaka -- Neutral / Painful (/ Tickling) folders -> proxy manifest
# ---------------------------------------------------------------------------
#
# Tanaka et al. organised face images by the mouse's emotional condition:
# Neutral (resting, no manipulation), Painful (after a painful stimulus), and
# Tickling (positive play). That is a 3-class *condition* label. It is NOT a
# human rater scoring each of the 5 Mouse Grimace Scale action units 0/1/2.
# The mapping below encodes condition as a crude all-same proxy score solely
# so the images can be used for pretraining or a binary pain/no-pain sanity
# check. Anyone reading a Tanaka-derived labels.csv must know that every row
# is proxy data -- hence the loud warning, on stdout, on stderr, and in the
# sidecar notes file that travels with the manifest.

TANAKA_CONDITION_ALIASES: dict[str, str] = {
    "neutral": "neutral",
    "normal": "neutral",
    "painful": "painful",
    "pain": "painful",
    "tickling": "tickling",
    "tickle": "tickling",
}

TANAKA_PROXY_SCORES: dict[str, tuple[int, ...]] = {
    "neutral": (0, 0, 0, 0, 0),   # Neutral/normal condition -> encoded as all-zero
    "painful": (2, 2, 2, 2, 2),   # Painful/pain condition -> encoded as all-two (PROXY)
    "tickling": (0, 0, 0, 0, 0),  # Tickling/tickle condition -> encoded as all-zero (PROXY)
}

TANAKA_WARNING = """\
======================================================================
WARNING -- TANAKA LABELS ARE A PROXY, NOT REAL MOUSE GRIMACE SCORES
======================================================================
The Tanaka dataset (Tanaka et al., PLoS ONE 2023) provides 3-class
EMOTIONAL-CONDITION labels -- Neutral / Painful / Tickling -- based on
what was done to the mouse. It does NOT provide human per-action-unit
Mouse Grimace Scale (MGS) scores.

This script encodes those conditions as a crude proxy so the images can
be used at all:
  * Neutral  -> every action unit = 0  (proxy)
  * Painful  -> every action unit = 2  (proxy)
  * Tickling -> every action unit = 0  (proxy, if included; see --tickling)

Consequences you must not hide:
  * A "total grimace score" of 0 or 10 from these rows is an artefact of
    this encoding, NOT a human measurement.
  * Per-action-unit accuracy against these rows measures condition
    classification, not grimace scoring. Report it that way, or not at all.
  * Never describe Tanaka-derived labels as "human MGS scores" in a paper,
    poster, accuracy screen, or README. Use real per-AU human-scored data
    (e.g. PainFace) for any claim about the 5 action units.
This warning is also recorded in manifest_notes.txt next to the manifest.
======================================================================"""


def warn_loudly(message: str) -> None:
    """Print a warning to BOTH stdout and stderr.

    Stderr alone is easy to miss when output is captured; stdout alone can be
    mistaken for normal progress. A proxy-label warning deserves to survive
    either way -- loud is the point.
    """
    print(message)
    print(message, file=sys.stderr)


def run_tanaka_mode(args: argparse.Namespace) -> int:
    images_dir = Path(args.images_dir)
    out_manifest = Path(args.out_manifest) if args.out_manifest else images_dir / "labels.csv"
    # --tickling: "zero" includes Tickling/ as all-zero proxy; "skip" drops it.
    include_tickling = args.tickling == "zero"
    mouse_pattern = re.compile(args.mouse_id_regex) if args.mouse_id_regex else None
    pseudo_group_size = int(getattr(args, "pseudo_group_size", 0) or 0)
    if pseudo_group_size < 0:
        print("ERROR: --pseudo-group-size must be >= 0.", file=sys.stderr)
        return 1

    if not images_dir.is_dir():
        print(f"ERROR: --images-dir is not a directory: {images_dir}", file=sys.stderr)
        return 1

    warn_loudly(TANAKA_WARNING)

    rows: list[dict] = []
    class_counts: Counter[str] = Counter()
    skipped_unknown_class = 0
    skipped_tickling = 0
    unknown_mouse_rows = 0
    pseudo_grouped_rows = 0

    # Sorted discovery: same extracted folder -> same manifest, byte for byte,
    # regardless of filesystem iteration order. Reproducibility first.
    image_files = sorted(
        (p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.relative_to(images_dir).as_posix().lower(),
    )

    for image_file in image_files:
        rel_path = image_file.relative_to(images_dir)
        rel_parts = rel_path.parts
        # The condition folder is the first path component (case-insensitive)
        # that names a known condition (paper names Neutral/Painful/Tickling or
        # actual Figshare archive folder names normal/pain/tickle).
        class_index = next(
            (i for i, part in enumerate(rel_parts) if part.lower() in TANAKA_CONDITION_ALIASES),
            None,
        )
        if class_index is None:
            skipped_unknown_class += 1
            continue
        condition = TANAKA_CONDITION_ALIASES[rel_parts[class_index].lower()]

        if condition == "tickling" and not include_tickling:
            skipped_tickling += 1
            continue

        # mouse_id, in order of reliability:
        # 1. --mouse-id-regex on the relative path, then on the file name;
        # 2. the folder directly under the condition folder, if any
        #    (Neutral/mouse_03/face.jpg -> mouse_03);
        # 3. optional contiguous-frame pseudo-blocks (--pseudo-group-size N),
        #    used when the public archive has flat numbered frames with no
        #    animal IDs (keeps adjacent frames in the same split, NOT true
        #    animal-level separation);
        # 4. "unknown" -- loud, counted below, never silently invented.
        mouse_id = extract_mouse_id(mouse_pattern, rel_path.as_posix(), image_file.name)
        if mouse_id is None and len(rel_parts) > class_index + 2:
            mouse_id = rel_parts[class_index + 1]
        if mouse_id is None and pseudo_group_size > 0:
            block_idx = class_counts[condition] // pseudo_group_size
            mouse_id = f"tanaka_{condition}_blk{block_idx:02d}"
            pseudo_grouped_rows += 1
        if mouse_id is None:
            mouse_id = "unknown"
            unknown_mouse_rows += 1

        scores = dict(zip(ACTION_UNITS, TANAKA_PROXY_SCORES[condition]))
        rows.append(
            {
                "image_path": relative_path(image_file, out_manifest.parent).as_posix(),
                "mouse_id": mouse_id,
                **scores,
            }
        )
        class_counts[condition] += 1

    if skipped_unknown_class:
        print(
            f"WARNING: skipped {skipped_unknown_class} image(s) not under a "
            f"Neutral/normal, Painful/pain or Tickling/tickle folder.",
            file=sys.stderr,
        )
    if skipped_tickling:
        print(
            f"WARNING: skipped {skipped_tickling} Tickling/tickle image(s) "
            f"(--tickling skip).",
            file=sys.stderr,
        )
    if pseudo_grouped_rows:
        print(
            f"WARNING: {pseudo_grouped_rows} row(s) assigned contiguous-frame "
            f"pseudo-groups of {pseudo_group_size} frames (--pseudo-group-size) "
            f"because the archive has no per-mouse IDs. This reduces adjacent-"
            f"frame leakage vs random splitting, but is NOT true mouse-level "
            f"separation -- report Tanaka metrics accordingly.",
            file=sys.stderr,
        )
    if unknown_mouse_rows:
        print(
            f"WARNING: {unknown_mouse_rows} row(s) got mouse_id='unknown' "
            f"(no --mouse-id-regex match and no per-mouse subfolder). "
            f"Mouse-level splitting cannot separate those images by animal; "
            f"supply --mouse-id-regex if the file names encode mouse identity.",
            file=sys.stderr,
        )

    if not rows:
        print(
            f"ERROR: no Neutral/normal, Painful/pain, or Tickling/tickle images "
            f"found under {images_dir}. Extract the Tanaka download first "
            f"(download_figshare.py --download --extract).",
            file=sys.stderr,
        )
        return 1

    write_manifest(out_manifest, rows)

    # Sidecar notes: the warning must travel WITH the manifest, because the
    # manifest will be copied to Colab/Drive and read long after this
    # terminal output is gone.
    notes_path = out_manifest.parent / "manifest_notes.txt"
    mice = sorted({row["mouse_id"] for row in rows})
    notes = "\n".join(
        [
            TANAKA_WARNING,
            "",
            f"Source directory: {images_dir.resolve()}",
            f"Manifest: {out_manifest.resolve()}",
            f"Rows written: {len(rows)}",
            f"Images per condition: {dict(sorted(class_counts.items()))}",
            f"Tickling handling: {'included as all-zero proxy' if include_tickling else 'skipped (--tickling skip)'}",
            f"Mouse-id regex: {args.mouse_id_regex or '(none; subfolder or fallback)'}",
            f"Pseudo-group size: {pseudo_group_size or '(disabled)'} (rows pseudo-grouped: {pseudo_grouped_rows})",
            f"Rows with mouse_id='unknown': {unknown_mouse_rows}",
            f"Skipped (not under a condition folder): {skipped_unknown_class}",
            f"Skipped Tickling (--tickling skip): {skipped_tickling}",
            f"Unique mouse_ids ({len(mice)}): {', '.join(mice)}",
            "",
            "Reminder: Neutral -> all 0 and Painful -> all 2 are PROXY encodings of",
            "3-class emotional-condition labels, not human per-AU MGS scores.",
            "",
        ]
    )
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text(notes, encoding="utf-8")

    print(
        f"wrote {len(rows)} proxy row(s) for {len(mice)} unique mouse_id(s) "
        f"-> {out_manifest} (notes: {notes_path})"
    )
    if len(mice) < 3:
        print(
            f"WARNING: only {len(mice)} unique mouse_id(s); mouse-level "
            f"train/val/test splitting needs at least 3 mice.",
            file=sys.stderr,
        )
    return 0


# ---------------------------------------------------------------------------
# Mode: validate -- check an existing canonical labels.csv
# ---------------------------------------------------------------------------


def run_validate_mode(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest)
    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 1

    errors: list[str] = []
    warnings: list[str] = []
    histograms: dict[str, Counter[int]] = {au: Counter() for au in ACTION_UNITS}
    mice: set[str] = set()
    image_count = 0
    missing_files = 0

    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_columns = [c for c in MANIFEST_COLUMNS if c not in fieldnames]
        if missing_columns:
            print(
                f"ERROR: {manifest}: missing required column(s): "
                f"{', '.join(missing_columns)}. Required columns: "
                f"{', '.join(MANIFEST_COLUMNS)}",
                file=sys.stderr,
            )
            return 1

        for line_number, raw in enumerate(reader, start=2):
            image_count += 1

            mouse_id = (raw.get("mouse_id") or "").strip()
            if not mouse_id:
                errors.append(f"{manifest}:{line_number}: empty mouse_id")
            else:
                mice.add(mouse_id)

            image_path = (raw.get("image_path") or "").strip()
            if not image_path:
                errors.append(f"{manifest}:{line_number}: empty image_path")
            else:
                # Mirror datasets.py exactly: absolute paths as-is, relative
                # paths resolved against the manifest's own directory.
                candidate = Path(image_path)
                resolved = candidate if candidate.is_absolute() else manifest.parent / candidate
                if not resolved.is_file():
                    missing_files += 1
                    errors.append(f"{manifest}:{line_number}: image file missing: {resolved}")

            for au in ACTION_UNITS:
                score = parse_score_strict(raw.get(au) or "")
                if score is None:
                    errors.append(
                        f"{manifest}:{line_number}: {au} must be an integer "
                        f"0, 1 or 2, got {(raw.get(au) or '')!r}"
                    )
                else:
                    histograms[au][score] += 1

    if image_count == 0:
        errors.append(f"{manifest}: no data rows (header only)")

    if len(mice) < 3:
        warnings.append(
            f"only {len(mice)} unique mouse_id(s) (< 3): mouse-level "
            f"train/val/test splitting cannot hold out separate validation "
            f"and test mice. Treat any metrics from this manifest with "
            f"extreme caution."
        )

    # Summary first (counts are useful even when validation fails), then the
    # problems, so a failing run still tells Shaun the shape of the data.
    print(f"manifest:        {manifest}")
    print(f"images (rows):   {image_count}")
    print(f"unique mice:     {len(mice)}")
    print(f"missing images:  {missing_files}")
    print("per-action-unit class histograms (count of score 0 / 1 / 2):")
    for au in ACTION_UNITS:
        hist = histograms[au]
        print(f"  {au:<20} 0={hist.get(0, 0)}  1={hist.get(1, 0)}  2={hist.get(2, 0)}")

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    if errors:
        print(f"INVALID: {len(errors)} problem(s) found:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1

    print("VALID: all checks passed.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and validate the canonical labels.csv manifest "
        "(image_path,mouse_id plus the 5 Mouse Grimace Scale action units, "
        "each scored 0/1/2).",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # --- csv ---------------------------------------------------------------
    csv_parser = subparsers.add_parser(
        "csv",
        help="adapt an arbitrary source CSV into canonical labels.csv",
    )
    csv_parser.add_argument("--source-csv", required=True, help="source CSV with per-AU scores")
    csv_parser.add_argument(
        "--images-dir",
        required=True,
        help="folder that the source CSV's image paths are relative to",
    )
    csv_parser.add_argument(
        "--out-manifest",
        default="labels.csv",
        help="canonical labels.csv to write (default: labels.csv in the cwd)",
    )
    csv_parser.add_argument("--image-col", default="image_path", help="source image-path column (default: image_path)")
    csv_parser.add_argument("--mouse-col", default="mouse_id", help="source mouse-id column (default: mouse_id)")
    csv_parser.add_argument("--orbital-col", "--orbital-tightening-col", dest="orbital_col", default="orbital_tightening", help="source orbital-tightening column (default: orbital_tightening)")
    csv_parser.add_argument("--nose-col", "--nose-bulge-col", dest="nose_col", default="nose_bulge", help="source nose-bulge column (default: nose_bulge)")
    csv_parser.add_argument("--cheek-col", "--cheek-bulge-col", dest="cheek_col", default="cheek_bulge", help="source cheek-bulge column (default: cheek_bulge)")
    csv_parser.add_argument("--ear-col", "--ear-position-col", dest="ear_col", default="ear_position", help="source ear-position column (default: ear_position)")
    csv_parser.add_argument("--whisker-col", "--whisker-change-col", dest="whisker_col", default="whisker_change", help="source whisker-change column (default: whisker_change)")
    csv_parser.add_argument(
        "--mouse-id-regex",
        default=None,
        help="optional regex with one capturing group to extract mouse_id "
        "from the mouse column / image path",
    )
    csv_parser.set_defaults(func=run_csv_mode)

    # --- tanaka --------------------------------------------------------------
    tanaka_parser = subparsers.add_parser(
        "tanaka",
        help="scan extracted Tanaka Neutral/Painful (/Tickling) folders and "
        "write a PROXY manifest (not real per-AU MGS scores -- see warning)",
    )
    tanaka_parser.add_argument(
        "--images-dir",
        required=True,
        help="extracted Tanaka directory containing Neutral/, Painful/ and "
        "optionally Tickling/ folders",
    )
    tanaka_parser.add_argument(
        "--out-manifest",
        default=None,
        help="canonical labels.csv to write (default: labels.csv inside "
        "--images-dir); manifest_notes.txt with the proxy warning is written "
        "next to it",
    )
    tanaka_parser.add_argument(
        "--mouse-id-regex",
        default=None,
        help="optional regex with one capturing group to extract mouse_id "
        "from each image's path/file name, e.g. 'mouse[_-]?(\\d+)'",
    )
    tanaka_parser.add_argument(
        "--tickling",
        choices=("zero", "skip"),
        default="zero",
        help="Tickling/tickle handling: 'zero' includes it as an all-zero proxy "
        "(default), 'skip' excludes Tickling/tickle images",
    )
    tanaka_parser.add_argument(
        "--pseudo-group-size",
        type=int,
        default=0,
        help="if > 0 and no mouse_id regex/subfolder exists, group sorted "
        "frames per condition into contiguous blocks of N frames (reduces "
        "adjacent-frame leakage; NOT true mouse-level separation)",
    )
    tanaka_parser.set_defaults(func=run_tanaka_mode)

    # --- validate ------------------------------------------------------------
    validate_parser = subparsers.add_parser(
        "validate",
        help="check an existing labels.csv (columns, image files, AU values, "
        "mouse_ids) and print counts + per-AU histograms",
    )
    validate_parser.add_argument(
        "--manifest",
        default="labels.csv",
        help="canonical labels.csv to check (default: labels.csv in the cwd); "
        "relative image_paths are resolved against its directory",
    )
    validate_parser.set_defaults(func=run_validate_mode)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
