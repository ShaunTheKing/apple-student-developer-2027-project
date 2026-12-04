"""Mouse grimace training pipeline.

Everything here runs on a laptop, WSL, or Colab. Nothing here ships to the
phone; the phone only gets the exported Core ML model.

Run scripts as modules from the repository root, for example:

    python -m training.src.train --synthetic
    python -m training.src.eval --checkpoint training/runs/synthetic/best.pt
"""

__all__ = ["config", "datasets", "models", "train", "eval"]
