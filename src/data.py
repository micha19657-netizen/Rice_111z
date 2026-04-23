from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import Config


@dataclass
class DataBundle:
    loaders: Dict[str, DataLoader]
    class_names: List[str]
    class_to_idx: Dict[str, int]


class AddGaussianNoise:
    """对输入张量添加高斯噪声（仅用于训练阶段）。"""

    def __init__(self, sigma: float) -> None:
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        self.sigma = sigma

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.sigma == 0:
            return x
        noisy = x + torch.randn_like(x) * self.sigma
        # 保持像素张量在合法范围，避免噪声导致异常值。
        return torch.clamp(noisy, min=0.0, max=1.0)


def build_transforms(
    input_size: int,
    mean: List[float],
    std: List[float],
    mode: str,
    sigma: float,
):
    if mode not in {"baseline", "noise_only", "noise_consistency"}:
        raise ValueError(f"Unsupported mode for data transforms: {mode}")

    train_ops = [
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ]
    # noise_only: 在数据增强阶段直接注入噪声。
    # noise_consistency: 训练循环里构造 x'，这里保持干净输入。
    if mode == "noise_only":
        train_ops.append(AddGaussianNoise(sigma))
    train_ops.append(transforms.Normalize(mean=mean, std=std))

    train_tf = transforms.Compose(train_ops)
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


def _check_split_dir(base_dir: Path, split: str) -> Path:
    # 显式检查 train/val/test 目录，避免误用或隐式重划分。
    split_dir = base_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return split_dir


def _validate_classes(found_classes: List[str], expected_classes: List[str], expected_num: int) -> None:
    # 先检查类别数量，防止模型输出维度与标签空间不一致。
    if len(found_classes) != expected_num:
        raise ValueError(
            f"Number of classes mismatch. Found {len(found_classes)} classes, expected {expected_num}."
        )

    if expected_classes:
        # 再检查类别集合与顺序，防止标签索引错位导致指标失真。
        if set(found_classes) != set(expected_classes):
            raise ValueError(
                "Class names mismatch.\n"
                f"Found classes: {found_classes}\n"
                f"Expected classes: {expected_classes}"
            )
        if found_classes != expected_classes:
            raise ValueError(
                "Class order mismatch. For reproducibility, class folder order must match config.data.class_names.\n"
                f"Found classes: {found_classes}\n"
                f"Expected classes: {expected_classes}"
            )


def build_dataloaders(config: Config) -> DataBundle:
    # 固定目录规则：{data_root}/{resolution}/{train|val|test}/{class_name}
    base_dir = Path(config.data.data_root) / str(config.data.resolution)
    if not base_dir.exists():
        raise FileNotFoundError(f"Resolution directory does not exist: {base_dir}")

    train_tf, eval_tf = build_transforms(
        input_size=config.data.input_size,
        mean=config.data.mean,
        std=config.data.std,
        mode=config.experiment.mode,
        sigma=config.experiment.sigma,
    )

    train_dir = _check_split_dir(base_dir, "train")
    val_dir = _check_split_dir(base_dir, "val")
    test_dir = _check_split_dir(base_dir, "test")

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    _validate_classes(train_ds.classes, config.data.class_names, config.data.num_classes)
    # 三个 split 的类别定义必须一致。
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError("train/val/test class folders are not consistent.")

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=config.data.train_batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=config.data.val_batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=config.data.val_batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
        ),
    }

    return DataBundle(loaders=loaders, class_names=train_ds.classes, class_to_idx=train_ds.class_to_idx)
