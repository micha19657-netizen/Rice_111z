from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.losses import consistency_mse_loss
from src.metrics import compute_metrics


_SUPPORTED_MODES = {"baseline", "noise_only", "noise_consistency"}


def _build_noisy_view_pre_normalize_then_normalize(
    images_norm: torch.Tensor,
    sigma: float,
    mean: List[float],
    std: List[float],
) -> torch.Tensor:
    """
    对已归一化张量构造 x'，等价于: ToTensor -> AddNoise -> Normalize。
    """
    if sigma == 0:
        return images_norm

    mean_t = torch.as_tensor(mean, device=images_norm.device, dtype=images_norm.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=images_norm.device, dtype=images_norm.dtype).view(1, -1, 1, 1)

    images_01 = images_norm * std_t + mean_t
    images_01_noisy = torch.clamp(images_01 + torch.randn_like(images_01) * sigma, min=0.0, max=1.0)
    return (images_01_noisy - mean_t) / std_t


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    mode: str = "baseline",
    sigma: float = 0.0,
    consistency_lambda: float = 0.0,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> float:
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"Unsupported training mode: {mode}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if consistency_lambda < 0:
        raise ValueError(f"consistency_lambda must be >= 0, got {consistency_lambda}")

    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
        with autocast_ctx:
            if mode == "noise_consistency":
                if mean is None or std is None:
                    raise ValueError("mean/std must be provided when mode='noise_consistency'.")

                logits_clean, features_clean = model(images, return_features=True)
                noisy_images = _build_noisy_view_pre_normalize_then_normalize(images, sigma=sigma, mean=mean, std=std)
                _, features_noisy = model(noisy_images, return_features=True)

                ce_loss = criterion(logits_clean, targets)
                cons_loss = consistency_mse_loss(features_clean, features_noisy)
                loss = ce_loss + consistency_lambda * cons_loss
            else:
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
    noisy_eval: bool = False,
    eval_sigma: float = 0.0,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> Dict:
    # 统一用于 val/test：返回 loss、acc、macro-f1、report、confusion matrix。
    if noisy_eval:
        if eval_sigma <= 0:
            raise ValueError(f"eval_sigma must be > 0 when noisy_eval=True, got {eval_sigma}")
        if mean is None or std is None:
            raise ValueError("mean/std must be provided when noisy_eval=True.")
        eval_mean = mean
        eval_std = std
    else:
        eval_mean = None
        eval_std = None

    model.eval()
    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if noisy_eval:
            assert eval_mean is not None and eval_std is not None
            images_for_model = _build_noisy_view_pre_normalize_then_normalize(
                images,
                sigma=eval_sigma,
                mean=eval_mean,
                std=eval_std,
            )
        else:
            images_for_model = images

        logits = model(images_for_model)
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
