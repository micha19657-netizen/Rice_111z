from __future__ import annotations

import torch.nn as nn

from src.config import Config


def build_criterion(config: Config) -> nn.Module:
    # 本阶段仅支持 baseline / noise_only，两者都使用 CE 损失。
    if config.experiment.mode not in {"baseline", "noise_only"}:
        raise ValueError(
            "Current implementation supports only mode in {'baseline', 'noise_only'}, "
            f"got: {config.experiment.mode}"
        )
    return nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
