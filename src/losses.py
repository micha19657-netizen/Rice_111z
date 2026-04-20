from __future__ import annotations

import torch.nn as nn

from src.config import Config


def build_criterion(config: Config) -> nn.Module:
    if config.experiment.mode != "baseline":
        raise ValueError(
            f"Current baseline implementation only supports mode='baseline', got: {config.experiment.mode}"
        )
    return nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)

