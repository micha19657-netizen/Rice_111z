from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config


_SUPPORTED_MODES = {"baseline", "noise_only", "noise_consistency"}


def build_criterion(config: Config) -> nn.Module:
    # 三种模式共享同一个分类损失，保持 baseline 主逻辑不变。
    if config.experiment.mode not in _SUPPORTED_MODES:
        raise ValueError(
            "Current implementation supports only mode in {'baseline', 'noise_only', 'noise_consistency'}, "
            f"got: {config.experiment.mode}"
        )
    return nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)


def consistency_mse_loss(features_clean: torch.Tensor, features_noisy: torch.Tensor) -> torch.Tensor:
    """L_cons = ||f(x) - f(x')||^2，按 batch 取均值。"""
    return F.mse_loss(features_clean, features_noisy)
