# Data

This folder holds download/prep scripts only. Raw data is not committed to
this repo and is gitignored, so no images or videos are stored here. These
scripts are training-side only (Mac/WSL/Colab); the iOS app in `app/` works
fully offline and has no network code.

## 1. Inspect, then download a Figshare dataset

Two candidate Figshare datasets are known to `download_figshare.py`:
`painface` (McCoy et al., DOI 10.6084/m9.figshare.23907651) and `tanaka`
(Tanaka et al., PLoS ONE 2023, DOI 10.6084/m9.figshare.22083137).
License `TODO(verify)`: Figshare's v2 API returns `license: null` for both
articles, so verify the license directly on each Figshare page or paper before
updating `CREDITS.md`.

```bash
# Always inspect first: prints the live license, total size, and every
# file's name/size/MD5 without downloading any dataset files.
python3 training/data/download_figshare.py --dataset painface --inspect
python3 training/data/download_figshare.py --dataset tanaka --inspect

# Download (MD5-verified) into training/data/<dataset>/raw/, and extract .zips.
python3 training/data/download_figshare.py --dataset painface --download --extract
python3 training/data/download_figshare.py --dataset tanaka --download --extract

# Print a ready-to-paste CREDITS.md table row (license fetched live).
python3 training/data/download_figshare.py --dataset tanaka --print-credit
```

## 2. Build the canonical `labels.csv`

`training/src/datasets.py` expects:
`image_path,mouse_id,orbital_tightening,nose_bulge,cheek_bulge,ear_position,whisker_change`
with every score an integer 0/1/2 and relative paths resolved from the
manifest's folder.

From a source CSV with human per-action-unit scores (column flags adapt any
source header names; defaults are the canonical names above):

```bash
python3 training/data/build_manifest.py csv \
  --source-csv training/data/painface/raw/source_labels.csv \
  --images-dir training/data/painface/raw \
  --out-manifest training/data/painface/labels.csv \
  --image-col <csv image column> --mouse-col <csv mouse column> \
  --orbital-col <csv orbital column> --nose-col <csv nose column> \
  --cheek-col <csv cheek column> --ear-col <csv ear column> \
  --whisker-col <csv whisker column>
```

From an extracted Tanaka directory (`Neutral/`, `Painful/`, optional
`Tickling/`). **Warning:** Tanaka labels are 3-class emotional conditions, not
human per-AU MGS scores — this mode encodes Neutral→all 0 and Painful→all 2
as a proxy, prints a loud warning, and records it in `manifest_notes.txt`
next to the manifest. Never present these rows as real MGS scores.

```bash
python3 training/data/build_manifest.py tanaka \
  --images-dir training/data/tanaka/raw/<extracted-folder> \
  --out-manifest training/data/tanaka/labels.csv \
  --mouse-id-regex 'mouse[_-]?([0-9]+)'   # optional; group 1 = mouse_id
```

## 3. Validate a manifest

```bash
python3 training/data/build_manifest.py validate \
  --manifest training/data/painface/labels.csv
python3 training/data/build_manifest.py validate \
  --manifest training/data/tanaka/labels.csv
```

Checks required columns, that every image file exists, every score is 0/1/2,
no blank `mouse_id`s; prints image/mouse counts and per-action-unit histograms,
and warns if there are fewer than 3 unique mice.
