from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import torch

# 使用无界面的绘图后端，确保脚本/服务器环境也能稳定保存图像。
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
    # 保持实验可复现性；CUDA 可用时同步设置 GPU 侧随机种子。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # cudnn 采用确定性设置，避免同配置重复训练结果漂移。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_str: str) -> torch.device:
    # 当配置为 cuda 但当前机器无 GPU 时自动降级到 CPU。
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def create_experiment_dir(output_root: str, exp_name: str) -> Path:
    # 每次实验创建带时间戳的独立目录，避免覆盖历史结果。
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(output_root) / f"{exp_name}_{ts}"
    (exp_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    (exp_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (exp_dir / "configs").mkdir(parents=True, exist_ok=True)
    return exp_dir


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def save_history_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix_csv(cm: np.ndarray, class_names: List[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + class_names)
        for class_name, row in zip(class_names, cm):
            writer.writerow([class_name] + row.tolist())


def save_confusion_matrix_png(cm: np.ndarray, class_names: List[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size > 0 else 0.0
    # 将计数直接标注在图中，方便快速定位易混类别。
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_eval_artifacts(metrics: Dict, class_names: List[str], output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 统一导出指标、分类报告与混淆矩阵，保证每次实验产物完整可追溯。
    summary = {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
    }
    save_json(summary, output_dir / f"{prefix}_metrics.json")
    save_text(metrics["report_text"], output_dir / f"{prefix}_classification_report.txt")
    save_json(metrics["report_dict"], output_dir / f"{prefix}_classification_report.json")

    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix_csv(cm, class_names, output_dir / f"{prefix}_confusion_matrix.csv")
    save_confusion_matrix_png(cm, class_names, output_dir / f"{prefix}_confusion_matrix.png")
