from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import Config


@dataclass
class DataBundle:
    loaders: Dict[str, DataLoader]
    class_names: List[str]
    class_to_idx: Dict[str, int]


def build_transforms(input_size: int, mean: List[float], std: List[float]):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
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
    # 显式检查 train/val/test 目录，避免隐式回退或自动重划分。
    split_dir = base_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return split_dir


def _validate_classes(found_classes: List[str], expected_classes: List[str], expected_num: int) -> None:
    # 先校验类别数量，防止少类/多类训练导致输出维度和标签不匹配。
    if len(found_classes) != expected_num:
        raise ValueError(
            f"Number of classes mismatch. Found {len(found_classes)} classes, expected {expected_num}."
        )

    if expected_classes:
        # 再校验类别集合与顺序，防止同名不同索引导致标签错位。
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
    # 目录约定: {data_root}/{resolution}/{train|val|test}/{class_name}
    base_dir = Path(config.data.data_root) / str(config.data.resolution)
    if not base_dir.exists():
        raise FileNotFoundError(f"Resolution directory does not exist: {base_dir}")

    train_tf, eval_tf = build_transforms(
        input_size=config.data.input_size,
        mean=config.data.mean,
        std=config.data.std,
    )

    train_dir = _check_split_dir(base_dir, "train")
    val_dir = _check_split_dir(base_dir, "val")
    test_dir = _check_split_dir(base_dir, "test")

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=eval_tf)
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    _validate_classes(train_ds.classes, config.data.class_names, config.data.num_classes)
    # 三个 split 的类别顺序必须一致，否则评估指标会失真。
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
