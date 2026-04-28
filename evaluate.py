from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import load_config
from src.data import build_dataloaders
from src.engine import evaluate
from src.losses import build_criterion
from src.model import build_model
from src.utils import resolve_device, save_eval_artifacts


_SUPPORTED_MODES = {"baseline", "noise_only", "noise_consistency"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on val/test split.")
    parser.add_argument("--config", type=str, default="configs/baseline_res224.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Evaluation split.")
    parser.add_argument("--data_root", type=str, default=None, help="Optional override for data.data_root.")
    parser.add_argument("--resolution", type=int, default=None, help="Optional override for data.resolution.")
    parser.add_argument("--input_size", type=int, default=None, help="Optional override for data.input_size.")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=sorted(_SUPPORTED_MODES),
        help="Optional override for experiment.mode.",
    )
    parser.add_argument("--sigma", type=float, default=None, help="Optional override for experiment.sigma.")
    parser.add_argument(
        "--consistency_lambda",
        type=float,
        default=None,
        help="Optional override for experiment.consistency_lambda.",
    )
    parser.add_argument(
        "--noisy_eval",
        type=str,
        default="false",
        choices=["true", "false"],
        help="Whether to enable noisy evaluation at eval time.",
    )
    parser.add_argument(
        "--eval_sigma",
        type=float,
        default=None,
        help="Noise sigma used when --noisy_eval=true. Falls back to config.experiment.sigma if not provided.",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Where to save metrics/report/cm artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # 评估阶段允许临时覆盖数据路径，不需要改动配置文件。
    if args.data_root is not None:
        config.data.data_root = args.data_root

    resolution_overridden = args.resolution is not None
    input_size_overridden = args.input_size is not None

    if resolution_overridden and input_size_overridden and args.resolution != args.input_size:
        raise ValueError(
            f"resolution ({args.resolution}) and input_size ({args.input_size}) must be equal."
        )

    if resolution_overridden:
        config.data.resolution = args.resolution
        config.data.input_size = args.resolution
    elif input_size_overridden:
        config.data.input_size = args.input_size
        config.data.resolution = args.input_size

    if config.data.resolution != config.data.input_size:
        raise ValueError(
            f"Config mismatch: data.resolution={config.data.resolution} "
            f"!= data.input_size={config.data.input_size}."
        )

    if args.mode is not None:
        config.experiment.mode = args.mode
    if args.sigma is not None:
        config.experiment.sigma = args.sigma
    if args.consistency_lambda is not None:
        config.experiment.consistency_lambda = args.consistency_lambda

    if config.experiment.mode not in _SUPPORTED_MODES:
        raise ValueError(
            "This evaluate entry supports mode in {'baseline', 'noise_only', 'noise_consistency'}. "
            f"Got mode={config.experiment.mode}"
        )
    if config.experiment.sigma < 0:
        raise ValueError(f"experiment.sigma must be >= 0, got {config.experiment.sigma}")
    if config.experiment.consistency_lambda < 0:
        raise ValueError(
            f"experiment.consistency_lambda must be >= 0, got {config.experiment.consistency_lambda}"
        )

    noisy_eval = args.noisy_eval.lower() == "true"
    if noisy_eval:
        eval_sigma = args.eval_sigma if args.eval_sigma is not None else config.experiment.sigma
        if eval_sigma <= 0:
            raise ValueError(
                f"Invalid noisy eval sigma: {eval_sigma}. "
                "When --noisy_eval=true, provide --eval_sigma > 0 or ensure config.experiment.sigma > 0."
            )
    else:
        eval_sigma = 0.0

    device = resolve_device(config.train.device)
    # 评估依然从现有 split 目录读取，保持和训练边界一致。
    data_bundle = build_dataloaders(config)

    model, backend = build_model(
        backbone_name=config.model.backbone,
        num_classes=config.data.num_classes,
        pretrained=False,
        allow_fallback=config.model.allow_fallback,
    )
    model = model.to(device)
    criterion = build_criterion(config).to(device)

    ckpt_path = Path(args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate(
        model=model,
        loader=data_bundle.loaders[args.split],
        criterion=criterion,
        device=device,
        class_names=data_bundle.class_names,
        noisy_eval=noisy_eval,
        eval_sigma=eval_sigma,
        mean=config.data.mean,
        std=config.data.std,
    )

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    else:
        out_dir = ckpt_path.parent.parent / "metrics"

    prefix = f"noisy_{args.split}_eval" if noisy_eval else f"{args.split}_eval"
    save_eval_artifacts(metrics, data_bundle.class_names, out_dir, prefix=prefix)

    print(f"[Info] Device: {device}")
    print(f"[Info] Model backend at eval time: {backend}")
    eval_tag = f"noisy_{args.split}" if noisy_eval else args.split
    print(
        f"[{eval_tag}] "
        f"loss={metrics['loss']:.5f}, "
        f"accuracy={metrics['accuracy']:.5f}, "
        f"macro_f1={metrics['macro_f1']:.5f}"
    )
    print(f"[Info] Artifacts saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
