#!/usr/bin/env python3
"""Download (or just inspect) the two verified Figshare mouse datasets.

This is a *training-side* script. It runs on a Mac / WSL / Colab machine where
Shaun prepares data for training, and it lives in ``training/data/`` next to the
other data-prep scripts. It is completely separate from the iOS app in ``app/``:
the app itself must work fully offline and contains no network code at all
(AGENTS.md section 2 and section 7, rule 1). Downloading datasets here, once,
on the training machine is how offline training data legitimately arrives.

Why Figshare's public API instead of scraping web pages or hardcoding URLs?
The API returns stable file names, sizes, download URLs and MD5 checksums in
one JSON document per article. That means we can:

* ``--inspect`` a dataset (license, sizes, checksums) without downloading a
  single dataset file -- always do this first, before committing disk space;
* verify every downloaded file byte-for-byte against Figshare's MD5, so a
  truncated or corrupted download fails loudly instead of silently poisoning
  training;
* print a CREDITS.md row built from the *live-fetched* license string, so we
  never paste an unverified license claim into the repo (AGENTS.md rule 4:
  never fabricate licenses; mark unknowns instead).

Standard library only (``urllib.request``, ``json``, ``hashlib``, ``zipfile``,
``pathlib``, ``argparse``) so the script runs anywhere Python 3 runs, with no
``pip install`` step to reproduce.

Known datasets (article IDs and DOIs are identifiers, not license claims --
the license is always fetched live and printed):

* ``painface`` -- McCoy et al., PainFace validation dataset,
  DOI 10.6084/m9.figshare.23907651
* ``tanaka`` -- Tanaka et al. (PLoS ONE 2023), Dataset of Mouse Facial
  Expressions, DOI 10.6084/m9.figshare.22083137

Examples (run from the repository root)::

    python3 training/data/download_figshare.py --dataset painface --inspect
    python3 training/data/download_figshare.py --dataset tanaka --download --extract
    python3 training/data/download_figshare.py --dataset tanaka --print-credit
"""

from __future__ import annotations

import argparse
import re
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# The two datasets this script knows about
# ---------------------------------------------------------------------------
# Only stable identifiers live here: the Figshare article ID and the DOI.
# Everything else (license, file list, checksums, exact title) is fetched from
# the Figshare API at run time, so the script cannot drift out of date if a
# dataset page is corrected upstream.

DATASETS: dict[str, dict[str, object]] = {
    "painface": {
        "article_id": 23907651,
        "doi": "10.6084/m9.figshare.23907651",
        "short_name": "PainFace validation dataset (McCoy et al.)",
        "how_used": (
            "Downloaded with training/data/download_figshare.py for "
            "grimace-model training and held-out evaluation; raw files stay "
            "local and are not committed"
        ),
        "why": (
            "TODO(verify): confirm archive contents after download; candidate "
            "source of PainFace mouse grimace validation data"
        ),
    },
    "tanaka": {
        "article_id": 22083137,
        "doi": "10.6084/m9.figshare.22083137",
        "short_name": "Dataset of Mouse Facial Expressions (Tanaka et al., PLoS ONE 2023)",
        "how_used": (
            "Downloaded with training/data/download_figshare.py as "
            "Neutral/Painful expression images for pretraining/proxy "
            "training; raw files stay local and are not committed"
        ),
        "why": (
            "Mouse facial-expression images labelled by emotional condition; "
            "a 3-class proxy signal, NOT per-action-unit human MGS scores "
            "(see the warning in build_manifest.py tanaka mode)"
        ),
    },
}

FIGSHARE_ARTICLE_URL = "https://api.figshare.com/v2/articles/{article_id}"

# Chunk size for streaming downloads / hashing. 1 MiB keeps memory flat even
# for multi-GB dataset files, and is large enough that the loop is not the
# bottleneck compared with the network.
CHUNK_SIZE = 1024 * 1024


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def fetch_metadata(article_id: int) -> dict:
    """Fetch one article's metadata JSON from the Figshare API.

    A descriptive User-Agent matters: it makes the training-side requests
    identifiable in Figshare's logs instead of looking like an anonymous bot,
    and it costs us nothing.
    """
    url = FIGSHARE_ARTICLE_URL.format(article_id=article_id)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "mouse-welfare-training-data/1.0 (stdlib urllib)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def license_info(metadata: dict) -> tuple[str, str]:
    """Return ``(license_name, license_url)`` exactly as Figshare reports it.

    The API normally returns ``{"name": ..., "url": ...}`` under ``license``,
    but we tolerate a plain string too. If Figshare gives us nothing usable we
    return a ``TODO(verify)`` marker rather than guessing -- AGENTS.md rule 4
    forbids fabricating license claims, and a visible TODO in a CREDITS.md row
    is vastly better than a confident wrong license.
    """
    licence = metadata.get("license")
    if isinstance(licence, dict):
        name = str(licence.get("name") or "").strip()
        url = str(licence.get("url") or "").strip()
        if name or url:
            return name or "TODO(verify): license name not returned by Figshare API", url
    elif isinstance(licence, str) and licence.strip():
        return licence.strip(), ""
    return "TODO(verify): license not returned by Figshare API", ""


def expected_md5(file_info: dict) -> str:
    """Figshare's per-file MD5 (``computed_md5``), or "" if it gave us none."""
    value = file_info.get("computed_md5") or file_info.get("md5") or ""
    return str(value).strip().lower()


def md5_of_file(path: Path) -> str:
    """MD5 hex digest of a file, computed by streaming (never loads it whole)."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    """Human-readable size for --inspect output, e.g. ``1.25 GiB``."""
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.2f} TiB"  # unreachable; keeps type-checkers happy


def safe_file_name(name: str) -> str:
    """Reduce a server-supplied file name to a plain basename.

    Figshare file names are normally plain, but a name is still untrusted
    input from the network: ``../../evil`` must never be allowed to write
    outside the output directory. Taking only the final component is the
    simplest defence, and dataset files are flat by design.
    """
    base = Path(str(name).replace("\\", "/")).name
    if not base:
        raise ValueError(f"unsafe or empty file name from Figshare: {name!r}")
    return base


# ---------------------------------------------------------------------------
# --inspect / --print-credit
# ---------------------------------------------------------------------------


def print_inspect(metadata: dict, dataset_key: str) -> None:
    """Print license, total size and every file -- downloading nothing."""
    info = DATASETS[dataset_key]
    license_name, license_url = license_info(metadata)
    files = metadata.get("files") or []
    total_size = sum(int(f.get("size") or 0) for f in files)

    print(f"Dataset:      {dataset_key} ({info['short_name']})")
    print(f"Title:        {metadata.get('title') or info['short_name']}")
    doi = str(metadata.get("doi") or info["doi"]).strip()
    print(f"DOI:          {doi}")
    print(f"License name: {license_name}")
    print(f"License URL:  {license_url or '(not provided by Figshare API)'}")
    print(f"Total size:   {format_size(total_size)} ({total_size} bytes, {len(files)} files)")
    print()
    print(f"{'File name':<60} {'Size':>14}  MD5 checksum (computed_md5)")
    print("-" * 110)
    for file_info in files:
        name = str(file_info.get("name") or "(unnamed)")
        size = int(file_info.get("size") or 0)
        print(f"{name:<60} {format_size(size):>14}  {expected_md5(file_info) or '(none provided)'}")


def markdown_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell (pipes/newlines break rows)."""
    return str(text).replace("|", "/").replace("\r", " ").replace("\n", " ").strip()


def print_credit(metadata: dict, dataset_key: str) -> None:
    """Print a ready-to-paste CREDITS.md table row from LIVE metadata.

    The license column uses the exact string Figshare just returned -- never a
    hardcoded claim in this file -- so the row pasted into CREDITS.md is as
    trustworthy as the source's own API response at download time.
    """
    info = DATASETS[dataset_key]
    license_name, license_url = license_info(metadata)
    doi = str(metadata.get("doi") or info["doi"]).strip()
    raw_title = str(metadata.get("title") or info["short_name"]).strip()
    title = re.sub(r"<[^>]+>", "", raw_title).strip()
    if "TODO(verify)" in license_name:
        print(
            "WARNING: Figshare API returned no license string; verify the license "
            "on the dataset web page before committing this row to CREDITS.md.",
            file=sys.stderr,
        )

    license_cell = license_name + (f" ({license_url})" if license_url else "")
    row = (
        f"| {markdown_cell(title)} "
        f"| https://doi.org/{markdown_cell(doi)} "
        f"| {markdown_cell(license_cell)} "
        f"| {markdown_cell(str(info['how_used']))} "
        f"| {markdown_cell(str(info['why']))} |"
    )
    print(row)


# ---------------------------------------------------------------------------
# --download (with MD5 verification and optional safe extraction)
# ---------------------------------------------------------------------------


def download_one(file_info: dict, out_dir: Path) -> Path:
    """Download one Figshare file into ``out_dir``, verifying its MD5.

    Why verify MD5 *after* downloading, before doing anything with the file?
    A truncated download (laptop slept, network dropped) that slips into
    training wastes GPU hours and produces confusing errors deep in PyTorch.
    hashlib streaming costs seconds; finding corruption at data-load time
    costs hours. On mismatch we delete the corrupt file: a wrong file left in
    ``raw/`` looks identical to a good one in a directory listing, and the
    next run might trust it.

    If the exact expected file is already present and its MD5 matches, we skip
    the download -- re-running the command after an interruption is a normal
    workflow, not an error.
    """
    file_name = safe_file_name(str(file_info.get("name") or ""))
    download_url = str(file_info.get("download_url") or "").strip()
    if not download_url.startswith("https://"):
        raise ValueError(
            f"Refusing non-HTTPS download_url for {file_name!r}: {download_url!r}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / file_name
    expected = expected_md5(file_info)

    if target.is_file() and expected and md5_of_file(target) == expected:
        print(f"already downloaded and MD5-verified, skipping: {target}")
        return target

    print(f"downloading {file_name} ...")
    request = urllib.request.Request(
        download_url,
        headers={"User-Agent": "mouse-welfare-training-data/1.0 (stdlib urllib)"},
    )
    with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as out:
        for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
            out.write(chunk)

    if expected:
        actual = md5_of_file(target)
        if actual != expected:
            target.unlink(missing_ok=True)
            raise ValueError(
                f"MD5 mismatch for {file_name}: expected {expected}, got {actual}. "
                f"Corrupt file deleted; re-run to download it again."
            )
        print(f"  MD5 verified: {expected}")
    else:
        # Figshare gave us no checksum for this file. Saying so out loud is
        # important: "unverified" must never silently become "trusted".
        print(f"  WARNING: Figshare provided no MD5 for {file_name}; downloaded file is unverified.",
              file=sys.stderr)
    return target


def is_within(path: Path, directory: Path) -> bool:
    """True if ``path`` is ``directory`` or inside it (both already resolved)."""
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip with strict zip-slip (path-traversal) protection.

    Why so strict? A zip from the internet is untrusted input. A crafted
    entry named ``../../../etc/...`` or ``/tmp/...`` would otherwise write
    outside ``dest_dir`` -- the classic "zip slip" attack. Defence in depth:

    1. reject absolute entry names outright;
    2. resolve every target path and require it to stay inside ``dest_dir``;
    3. reject symlink entries (a symlink extracted first, then a file written
       *through* it, would escape the resolved-path check at step 2 in some
       extraction orders -- simplest to refuse symlinks entirely; dataset
       zips do not need them).

    Extraction goes to ``dest_dir`` which the caller sets to a per-zip folder,
    so two archives containing e.g. ``images/...`` cannot overwrite each
    other's members.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if not name:
                continue
            # Defence 1: absolute names (POSIX or Windows drive style).
            if name.startswith(("/", "\\")) or (len(name) > 1 and name[1] == ":"):
                raise ValueError(f"refusing absolute zip entry {name!r} in {zip_path.name}")
            # Defence 3: symlink / special-file entries. The Unix file type
            # lives in the high 16 bits of external_attr.
            file_type = (member.external_attr >> 16) & 0o170000
            if file_type == 0o120000:
                raise ValueError(f"refusing symlink zip entry {name!r} in {zip_path.name}")

            target = (dest_dir / name).resolve()
            # Defence 2: the resolved target must stay inside dest_dir. This
            # also catches ".." components after normalisation.
            if not is_within(target, dest_resolved):
                raise ValueError(
                    f"refusing zip entry {name!r} in {zip_path.name}: "
                    f"it would escape the extraction directory (zip-slip protection)"
                )

            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as out:
                for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                    out.write(chunk)
    print(f"extracted {zip_path.name} -> {dest_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect, download, or credit one of the two verified Figshare "
            "mouse datasets. Training-side only; the iOS app stays offline."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="which Figshare dataset to work with (required)",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="fetch metadata and print license, total size and every file's "
        "name/size/MD5 -- without downloading any dataset files",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download every file (MD5-verified) into --out-dir",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="after --download, safely extract any .zip files "
        "(strict zip-slip protection; see safe_extract_zip)",
    )
    parser.add_argument(
        "--print-credit",
        action="store_true",
        help="print a ready-to-paste CREDITS.md markdown table row built from "
        "the live-fetched license string",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="download directory (default: training/data/<dataset>/raw "
        "next to this script); raw downloads are gitignored, never committed",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (args.inspect or args.download or args.print_credit):
        parser.error("choose at least one action: --inspect, --download, and/or --print-credit")
    if args.extract and not args.download:
        parser.error("--extract only makes sense together with --download")

    info = DATASETS[args.dataset]
    out_dir = args.out_dir or (Path(__file__).resolve().parent / args.dataset / "raw")

    # One metadata fetch serves every requested action: --inspect shows it,
    # --download needs its file list/checksums, --print-credit quotes its
    # license. Fetching once also guarantees all three agree with each other.
    try:
        metadata = fetch_metadata(int(info["article_id"]))
        if args.inspect:
            print_inspect(metadata, args.dataset)
        if args.print_credit:
            if args.inspect:
                print()
            print_credit(metadata, args.dataset)
        if args.download:
            files = metadata.get("files") or []
            if not files:
                print(f"ERROR: Figshare returned no files for {args.dataset}", file=sys.stderr)
                return 1
            downloaded = [download_one(file_info, out_dir) for file_info in files]
            if args.extract:
                for zip_path in downloaded:
                    if zip_path.suffix.lower() == ".zip":
                        safe_extract_zip(zip_path, out_dir / zip_path.stem)
            print(f"done: {len(downloaded)} file(s) in {out_dir}")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        # ValueError covers MD5 mismatch, zip-slip refusal, and bad file
        # names -- all data problems Shaun must see verbatim, not a traceback.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
