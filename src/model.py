from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class BaselineClassifier(nn.Module):
    """
    Baseline classifier with an explicit feature head.
    Keeping features exposed allows clean extension to consistency loss later.
    """

    def __init__(self, encoder: nn.Module, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.encoder(x)
        logits = self.head(features)
        # 为后续一致性约束实验预留接口: 可同时返回 logits 和中间特征。
        if return_features:
            return logits, features
        return logits


def _build_timm_resnetrs50(pretrained: bool):
    import timm

    # num_classes=0 + global_pool='avg' 用于仅提取 backbone 特征。
    encoder = timm.create_model("resnetrs50", pretrained=pretrained, num_classes=0, global_pool="avg")
    feature_dim = encoder.num_features
    return encoder, feature_dim


def _build_torchvision_resnet50(pretrained: bool):
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.DEFAULT if pretrained else None
    backbone = resnet50(weights=weights)
    feature_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, feature_dim


def build_model(
    backbone_name: str,
    num_classes: int,
    pretrained: bool = True,
    allow_fallback: bool = False,
) -> Tuple[nn.Module, str]:
    """
    Returns:
      model: classifier model
      backend: backend description string for experiment records
    """
    backbone_name = backbone_name.lower()
    if backbone_name != "resnetrs50":
        raise ValueError(f"Unsupported backbone in baseline: {backbone_name}. Expected: resnetrs50")

    try:
        # 优先使用实验设定的 ResNetRS50。
        encoder, feature_dim = _build_timm_resnetrs50(pretrained=pretrained)
        backend = "timm/resnetrs50"
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                "Failed to build timm/resnetrs50. "
                "Please install/verify `timm` (e.g., `pip install timm`) "
                "or set `model.allow_fallback: true` in config to enable torchvision fallback."
            ) from exc

        # 仅在显式允许时才回退到 torchvision/resnet50。
        encoder, feature_dim = _build_torchvision_resnet50(pretrained=pretrained)
        backend = "torchvision/resnet50_fallback"

    model = BaselineClassifier(encoder=encoder, feature_dim=feature_dim, num_classes=num_classes)
    return model, backend
