"""The grimace model: a small ImageNet backbone plus five 3-way heads.

Design in one sentence: one shared feature extractor, five independent
3-outcome classifiers, one for each Mouse Grimace Scale action unit.

Why five heads instead of one 11-way "total score" head?
    The total is a *sum* of five separate human judgements. Learning the five
    judgements and adding them up matches how raters actually work, keeps the
    output interpretable in the app ("ears flattened, eyes narrowed"), and means
    a partly-correct prediction still produces a sensible total.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from .config import (
    MAX_TOTAL_SCORE,
    NUM_ACTION_UNITS,
    SCORES_PER_ACTION_UNIT,
    TrainConfig,
)


class GrimaceNet(nn.Module):
    """Backbone + one linear head per action unit.

    ``forward`` returns logits of shape ``(batch, 5, 3)``: for each image, one
    row of three logits per action unit, for scores 0, 1, and 2.
    """

    def __init__(
        self,
        backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        num_action_units: int = NUM_ACTION_UNITS,
        num_classes_per_au: int = SCORES_PER_ACTION_UNIT,
        dropout: float = 0.2,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.num_action_units = num_action_units
        self.num_classes_per_au = num_classes_per_au
        self.image_size = image_size

        # num_classes=0 tells timm to drop its own ImageNet classifier and hand
        # back pooled features. We attach our own heads instead of throwing that
        # information away.
        #
        # pretrained=True downloads ImageNet weights once (needs network, and a
        # ~10 MB cache). pretrained=False trains from scratch: fine for the
        # synthetic smoke test, much worse on real data.
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0
        )
        features = self._probe_feature_dim()

        # ModuleList, not a single Linear, so each head keeps its own weights and
        # its own gradient. Dropout before each head (config.dropout) adds
        # regularisation right where five small classifiers can overfit.
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Dropout(dropout), nn.Linear(features, num_classes_per_au))
            for _ in range(num_action_units)
        )

    def _probe_feature_dim(self) -> int:
        """Measure the backbone's real output width with one dummy image.

        Why not just use ``self.backbone.num_features``? Because it is not always
        the width of the pooled output. For ``mobilenetv3_small_100`` timm reports
        ``num_features=576`` but ``num_classes=0`` keeps the 576->1024 hidden layer,
        so the tensor that actually comes out is 1024 wide. Trusting the attribute
        produces a confusing matrix-multiply error at the first forward pass.

        One forward pass of a blank image is a few milliseconds, and it works for
        every timm architecture instead of special-casing this one.
        """
        was_training = self.backbone.training
        # eval() keeps BatchNorm from complaining about a batch of one.
        self.backbone.eval()
        try:
            with torch.no_grad():
                probe = torch.zeros(1, 3, self.image_size, self.image_size)
                return int(self.backbone(probe).shape[-1])
        except RuntimeError:
            # A few backbones require their exact training resolution; fall back
            # to the declared width rather than failing to build at all.
            return int(self.backbone.num_features)
        finally:
            self.backbone.train(was_training)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)  # (batch, num_features)
        # stack over dim=1 -> (batch, num_action_units, num_classes_per_au)
        return torch.stack([head(features) for head in self.heads], dim=1)


def build_model(config: TrainConfig, pretrained: bool | None = None) -> GrimaceNet:
    """Build the model described by a :class:`TrainConfig`.

    ``pretrained`` overrides the config, which is what evaluation uses: loading
    our own checkpoint never needs ImageNet weights, so it must never touch the
    network.
    """
    return GrimaceNet(
        backbone=config.backbone,
        pretrained=config.pretrained if pretrained is None else pretrained,
        num_action_units=NUM_ACTION_UNITS,
        num_classes_per_au=config.num_classes_per_au,
        # Dropout has no weights, so any value loads any checkpoint's state_dict;
        # the Sequential(Dropout, Linear) layout (and its "heads.N.1.*" keys) stays
        # the same even at 0.0. eval()/export also switch dropout off entirely.
        dropout=config.dropout,
        image_size=config.image_size,
    )


def predict_total_score(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert per-action-unit logits into total grimace scores (0-10).

    Returns ``(expected_total, argmax_total)``, both shaped ``(batch,)``:

    * ``expected_total`` - the probability-weighted average score per action
      unit, summed. A float, so it can express "probably a 1" and is the right
      thing to average across video frames and to correlate with human scores.
    * ``argmax_total`` - the single most likely score per action unit, summed.
      An integer, so it is what the app shows as a decision and what the
      pain/no-pain cut is applied to.

    Both are on the 0-10 scale the app displays.
    """
    if logits.dim() != 3:
        raise ValueError(
            f"expected logits of shape (batch, action_units, classes), got {tuple(logits.shape)}"
        )

    num_classes = logits.shape[-1]
    if num_classes != SCORES_PER_ACTION_UNIT:
        raise ValueError(
            f"expected {SCORES_PER_ACTION_UNIT} classes per action unit, got {num_classes}"
        )

    # [0, 1, 2] on the same device/dtype as the logits.
    score_values = torch.arange(num_classes, device=logits.device, dtype=logits.dtype)

    probabilities = torch.softmax(logits, dim=-1)  # (B, AU, classes)
    expected_total = (probabilities * score_values).sum(dim=-1).sum(dim=-1)

    argmax_total = logits.argmax(dim=-1).sum(dim=-1)

    return expected_total, argmax_total


__all__ = [
    "GrimaceNet",
    "MAX_TOTAL_SCORE",
    "build_model",
    "predict_total_score",
]
