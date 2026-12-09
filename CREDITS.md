# Credits

Every dataset, model, library, and asset used here needs a license and a reason for use. Add one row per item.

| Name | Source URL | License | How used | Why |
|---|---|---|---|---|
| Dataset of Mouse Facial Expressions (Tanaka et al., PLoS ONE 2023) | https://doi.org/10.6084/m9.figshare.22263865 | TODO(verify) (Figshare API returned `license: null`; verify on Figshare page before submission) | Offline training of the initial condition-proxy `GrimaceNet.mlpackage` prototype (9,297 images; 3-class emotional condition proxy, not human per-AU MGS scores) | Public mouse facial expression dataset for first-pass offline pain/no-pain prototype training |
| PyTorch & timm (`mobilenetv3_small_100`) | https://github.com/huggingface/pytorch-image-models | Apache-2.0 | Offline model training in Google Colab (`training/src/`); not bundled in the iOS app | Lightweight pretrained vision backbone suitable for < 30 MB mobile Core ML export |
| coremltools | https://github.com/apple/coremltools | BSD-3-Clause | Converting and 8-bit quantizing PyTorch checkpoints to `.mlpackage` (`training/export/`); not bundled in the iOS app | Apple's official converter for on-device Core ML inference |
