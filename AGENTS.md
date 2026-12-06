# AGENTS.md — Mouse Welfare App (Swift Student Challenge 2027)

Handoff brief for coding agents (OpenCode, Gemini CLI, or any agent in T3 Code).
Read this whole file before writing code. The human owner is Shaun, a CS sophomore.
This is a solo competition entry: explain non-obvious code so Shaun understands and owns every line.

---

## 1. Pitch

**"Record 15 seconds, get a welfare report."**

An offline iPhone app for research labs that cannot afford specialized imaging equipment.
It scores pain in lab mice from short videos, tracks activity and posture, and flags animals
that may be suffering, so researchers can act earlier. A stretch feature estimates the size of
tumors under the skin from a photo plus a printed reference card.

Framing: a low-cost, first-pass prototype. Never claim it replaces validated equipment.

---

## 2. Competition rules (Swift Student Challenge 2027) — hard constraints

- Submission window: **Feb 8–28, 2027**. Target submission: **Feb 20**.
- Any Apple platform. We target **iPhone/iPad (iOS/iPadOS)**.
- Must be built with and run on **Xcode 27 or Swift Playground 4.7+**.
- Format: Xcode app or app playground, in a ZIP **≤ 500 MB**. Command-line tools/packages are not eligible.
- **Must work fully offline.** No network calls anywhere. All models, sample videos, and assets ship inside the app.
- Judges must be able to experience it in **≤ 3 minutes**.
- All content in **English**.
- **Individual work.** Third-party open-source code and public-domain media are allowed only with credit and an explanation of why they were used. Track every one in `CREDITS.md`.
- Before relying on on-device Apple Intelligence (Foundation Models framework), Shaun must confirm the 2027 terms allow it: https://developer.apple.com/swift-student-challenge/policy/

---

## 3. Scope

### Must have
1. **Pain score from video face frames**
   - Sample video at ~5–10 fps (AVFoundation).
   - Detect/crop the mouse face; skip blurry or turned-away frames.
   - Grimace model scores the 5 Mouse Grimace Scale action units (orbital tightening, nose bulge, cheek bulge, ear position, whisker change), each 0–2 → total 0–10.
   - Aggregate across frames (median), report a confidence value.
2. **Activity and posture from body masks (pixel-based, no pose keypoints)**
   - Mouse vs background mask per frame. Try in this order:
     a) background subtraction (fixed camera),
     b) Vision `VNGenerateForegroundInstanceMaskRequest`,
     c) small custom segmentation model.
   - From masks compute: centroid → distance and speed; immobility time; area and elongation (ellipse fit) → hunched/compact flag; frame-difference motion energy.
   - Simple thresholds (later: small classifier) → bouts: active, resting, grooming, hunched.
3. **Welfare dashboard**
   - Per-mouse results screen: pain score, activity timeline, posture flags, 7-day trend (Swift Charts).
   - Alerts (e.g. "Pain rising for 3 days").
   - Low-confidence results flagged for human review.
   - "How accurate is this?" screen showing held-out test results.
4. **Demo mode**
   - Bundled 10–20 s clips replayed as if live, so judges need no mouse. Full flow ≤ 90 s.

### Stretch (only if ahead of schedule by mid-January)
- **Tumor size from photo**: segmentation mask + printed reference card (pixels → mm) → length, width, area; volume ≈ L × W² / 2; optional rough height from a monocular depth model or a side photo. Subcutaneous tumors only.
- Plain-English welfare note from the on-device language model (with a template fallback).

### Out of scope
- Keypoint pose tracking, 3D tumor reconstruction from video, internal (non-subcutaneous) tumors, any cloud/backend.

---

## 4. Architecture

```
repo/
├── AGENTS.md            # this file
├── CREDITS.md           # every dataset, model, library, and asset with license + why used
├── training/            # Python, runs on Google Colab (GPU) or WSL
│   ├── data/            # NOT committed; download scripts only
│   ├── notebooks/       # Colab notebooks
│   ├── src/             # datasets, models, train, eval, export
│   └── export/          # coremltools conversion → .mlpackage
├── app/                 # Xcode 27 project (iOS/iPadOS), SwiftUI
│   ├── Models/          # .mlpackage files (bundled)
│   ├── Demo/            # bundled demo clips
│   ├── Pipeline/        # VideoReader, FaceSelector, GrimaceScorer, BodyMasker, BehaviorFeatures
│   ├── Features/        # Capture, Results, Dashboard, Accuracy screens
│   └── Storage/         # local persistence (SwiftData), no network
└── docs/                # results, screenshots, submission text drafts
```

### Training side (Python)
- PyTorch + timm. Small backbones only (MobileNetV3 / EfficientNet-B0 / similar).
- Optional self-supervised pretraining (JEPA, DINO, or SimCLR) on **unlabeled** mouse frames, then fine-tune on labeled grimace data. Budget: ~60–120 Colab GPU hours total (use T4/L4, mixed precision, checkpoint to Google Drive).
- Always keep a held-out test split that is never used for training or tuning. Report accuracy, per-action-unit agreement, and correlation with human scores.
- Benchmark to compare against: a published automated mouse grimace system reported ~94% pain/no-pain accuracy and r = 0.75 with human scores.
- Export with coremltools (runs on Linux), quantize to 8-bit, target < 30 MB per model.

### App side (Swift)
- SwiftUI, AVFoundation, Vision, Core ML, Swift Charts, SwiftData.
- Run inference off the main thread (Swift concurrency). Target: analyze a 15 s clip in < 10 s on a recent iPhone.
- Accessibility: VoiceOver labels on every chart and score, Dynamic Type, color-blind-safe palette (never color-only meaning).

---

## 5. Data (status: NOT yet secured — first priority)

Need, each with a license that allows use and redistribution of derived models:
- Mouse face images/video with human grimace scores.
- Unlabeled mouse video (for pretraining and body-mask testing).
- (Stretch) subcutaneous tumor photos.

Candidates to evaluate (licenses **unverified**):
- "Dataset of Mouse Facial Expressions" on figshare (Tanaka et al., PLoS ONE 2023).
- Public mouse behavior datasets (e.g. CalMS21, MABe) for unlabeled video.

Rules: record every source + license in `CREDITS.md`. Do not use lab (Lin Lab / BehaviorScope-X) code or data without written permission and credit.

Validation without lab access:
1. Held-out public test set (main result).
2. Comparison to the published benchmark above.
3. Tumor stretch: clay/silicone "phantom" bumps of known size, error vs ruler/calipers.
4. Public mouse clips never seen in training.
5. On-device speed: fps, seconds per clip, model MB.

---

## 6. Timeline

| Dates | Goal | Done when |
|---|---|---|
| Dec 4–16 | Shaun has exams. Prep only. | Data sources chosen; repo scaffolded; training script skeleton runs on a tiny sample |
| Dec 17–Jan 10 | Grimace model | Trained model beats a simple baseline on held-out set; exported .mlpackage runs on iPhone |
| Jan 11–25 | Video pipeline + body masks + dashboard | 15 s demo clip → pain score + activity timeline + alert, fully offline |
| (trip) | Lab feedback in India (Manipal, then Deralakatte) | Notes/quotes from researchers |
| Jan 26–Feb 7 | Polish | 3-minute demo flow, accessibility pass, accuracy screen, CREDITS.md complete |
| Feb 8–20 | Submit | ZIP < 500 MB tested offline on a clean device |

---

## 7. Rules for agents

1. **No network code.** No URLSession, analytics, or remote model downloads in the app.
2. Ask before adding any dependency; prefer Apple frameworks. Add every accepted dependency to `CREDITS.md`.
3. Small, reviewable changes. One feature per branch/PR. Explain the "why" in comments for anything non-trivial.
4. Never fabricate results, accuracy numbers, or dataset licenses. Mark unknowns as `TODO(verify)`.
5. Keep training code reproducible: fixed seeds, config files, logged metrics.
6. Swift app requires a Mac with Xcode 27. Python training can run in WSL or Colab.
7. UI copy: sentence case, plain language, no overclaiming ("estimate", "first-pass", "check by eye").

### Agent roles (T3 Code orchestration)

| Role | Model | T3 Code target | Why |
|---|---|---|---|
| **Orchestrator** | Gemini 4 Neon (medium) | `antigravity_2` / `gemini-4-neon` (`thought_level: medium`) | Planning, judgment, and delegation; the main agent Shaun talks to |
| **Reviewer** | Claude Opus 5.5 (medium) | `claudeAgent` / `claude-opus-5-5` (`effort: medium`) | Strong, independent model from the developer's to catch mistakes |
| **Developer** | SubQ Savant 1.4 Free | `opencode` / `opencode/subq-savant-1.4-free` (`variant: high`; fallback: `opencode/deepseek-v4.1-flash-free`, `opencode-go/deepseek-v4.1-flash`) | Free, massive-context coding model for the bulk of the code |
| **Developer (Important / High-Accuracy)** | Claude Opus 5.5 (medium) | `claudeAgent` / `claude-opus-5-5` (`effort: medium`) | Accuracy-critical code (ML splits/metrics, Core ML math, tricky concurrency or bug fixes) |
| **Researcher** | Gemini 4 Neon (medium) | `antigravity_2` / `gemini-4-neon` (`thought_level: medium`) | Reading pages and writing summaries |
| **Tester** | Hy4 Flash (free) | `opencode` / `opencode/hy4-flash-free` | Running tests and reporting results |
| **Explainer** | Hy4 Flash (free) | `opencode` / `opencode/hy4-flash-free` | Plain-language write-ups |

---

## 8. Starter prompts

Use one at a time.

**Prompt 1 — scaffold**
> Read AGENTS.md. Create the repo structure in section 4 with placeholder READMEs, an empty CREDITS.md with a table (name, source URL, license, how used, why), and a .gitignore that excludes training/data and large model files. Don't write app code yet.

**Prompt 2 — data audit**
> Read AGENTS.md section 5. For each candidate dataset, find the official page and report: what it contains, size, whether it has grimace scores or behavior labels, and the exact license. Flag any that forbid redistribution or commercial use. Don't download anything yet.

**Prompt 3 — training skeleton**
> Read AGENTS.md section 4 (training side). Write a minimal PyTorch training pipeline in training/src: dataset class for face crops with 5 action-unit labels, MobileNetV3 backbone via timm with a 5-head output (0/1/2 each), train/val/test split with a fixed seed, and an eval script reporting accuracy and Pearson r of total score vs human score. Add a Colab notebook that runs it. Use a tiny fake dataset so it runs end to end.

**Prompt 4 — Core ML export**
> Write training/export/export_coreml.py that converts the trained model to an 8-bit .mlpackage with coremltools, with image input preprocessing matching training, and prints the file size.

**Prompt 5 — app skeleton (on a Mac)**
> Read AGENTS.md sections 3–4. Create a SwiftUI iOS app in app/ with: a demo-mode screen that plays a bundled clip, a VideoReader that samples frames at 5 fps with AVFoundation, a placeholder GrimaceScorer protocol, and a Results screen matching section 3. No network code.
