from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import torch


FIXED_SIGMA = 0.001
TARGET_LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize lambda comparison experiments into one CSV.")
    parser.add_argument(
        "--experiments_root",
        type=str,
        default="./experiments",
        help="Root directory containing experiment output folders.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="./experiments/lambda_comparison_summary.csv",
        help="Path to output summary CSV.",
    )
    return parser.parse_args()


def format_float(value: float) -> str:
    return f"{value:g}"


def find_latest_experiment_dir(experiments_root: Path, sigma: float, consistency_lambda: float) -> Path:
    sigma_name = format_float(sigma)
    lambda_name = format_float(consistency_lambda)
    prefix = f"noise_consistency_res224_sigma{sigma_name}_lambda{lambda_name}_"
    candidates = [p for p in experiments_root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not candidates:
        raise FileNotFoundError(
            f"Missing experiment for sigma={sigma_name}, lambda={lambda_name}. "
            f"Expected folder prefix: {prefix} under {experiments_root}"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_best_checkpoint_path(exp_dir: Path) -> Path:
    best_summary_path = exp_dir / "metrics" / "best_summary.json"
    if not best_summary_path.exists():
        raise FileNotFoundError(f"Missing best_summary.json: {best_summary_path}")

    with best_summary_path.open("r", encoding="utf-8") as f:
        best_summary = json.load(f)

    ckpt_str = best_summary.get("best_checkpoint")
    if not ckpt_str:
        raise ValueError(f"`best_checkpoint` is missing in {best_summary_path}")

    checkpoint_path = Path(ckpt_str)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(path: Path) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    args = parse_args()
    experiments_root = Path(args.experiments_root)
    if not experiments_root.exists():
        raise FileNotFoundError(f"Experiments root does not exist: {experiments_root}")

    rows: List[Dict] = []
    for consistency_lambda in TARGET_LAMBDAS:
        exp_dir = find_latest_experiment_dir(experiments_root, sigma=FIXED_SIGMA, consistency_lambda=consistency_lambda)
        checkpoint_path = read_best_checkpoint_path(exp_dir)
        checkpoint = load_checkpoint(checkpoint_path)

        config = checkpoint.get("config", {})
        exp_cfg = config.get("experiment", {}) if isinstance(config, dict) else {}
        data_cfg = config.get("data", {}) if isinstance(config, dict) else {}

        row = {
            "experiment_name": exp_dir.name,
            "mode": exp_cfg.get("mode", "noise_consistency"),
            "resolution": data_cfg.get("resolution", 224),
            "sigma": exp_cfg.get("sigma", FIXED_SIGMA),
            "lambda": exp_cfg.get("consistency_lambda", consistency_lambda),
            "best_val_macro_f1": checkpoint.get("val_macro_f1"),
            "best_val_accuracy": checkpoint.get("val_accuracy"),
            "best_epoch": checkpoint.get("epoch"),
            "checkpoint_path": str(checkpoint_path),
        }
        rows.append(row)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_name",
        "mode",
        "resolution",
        "sigma",
        "lambda",
        "best_val_macro_f1",
        "best_val_accuracy",
        "best_epoch",
        "checkpoint_path",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Done] Summary saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
