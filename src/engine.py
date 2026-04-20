from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.metrics import compute_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = False,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        # 仅在 CUDA + 配置开启时启用 AMP，CPU 路径保持普通精度。
        autocast_ctx = torch.cuda.amp.autocast() if use_amp else nullcontext()
        with autocast_ctx:
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
) -> Dict:
    # 统一用于 val/test：返回 loss、acc、macro-f1、report、confusion matrix。
    model.eval()
    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        preds = torch.argmax(logits, dim=1)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    metrics = compute_metrics(y_true=y_true, y_pred=y_pred, class_names=class_names)
    metrics["loss"] = running_loss / max(total_samples, 1)
    return metrics
