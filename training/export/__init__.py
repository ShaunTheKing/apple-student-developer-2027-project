"""Core ML export for the grimace model.

This package is the only place in the repository that imports ``coremltools``.
It is deliberately separate from ``training/src`` because:

* ``coremltools`` is heavy and only installable on some Python versions, while
  training has to run on Colab;
* the phone app only ever receives the resulting ``.mlpackage``, never this code.

Run from the repository root:

    python -m training.export.export_coreml --checkpoint <path> --output <path.mlpackage>
"""
