from __future__ import annotations

import argparse

import torch

from src.config import load_config, save_config
from src.data import build_dataloaders
from src.engine import evaluate, train_one_epoch
from src.losses import build_criterion
from src.model import build_model
from src.utils import (
    create_experiment_dir,
    resolve_device,
    save_eval_artifacts,
    save_history_csv,
    save_json,
    set_seed,
)


_SUPPORTED_MODES = {"baseline", "noise_only", "noise_consistency"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline/noise_only/noise_consistency for rice stage classification.")
    parser.add_argument("--config", type=str, default="configs/baseline_res224.yaml", help="Path to YAML config.")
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
    parser.add_argument("--experiment_name", type=str, default=None, help="Optional override for experiment.name.")
    parser.add_argument(
        "--run_test_after_train",
        type=str,
        default=None,
        choices=["true", "false"],
        help="Optional override for evaluate.run_test_after_train.",
    )
    return parser.parse_args()


def _format_float_for_name(value: float) -> str:
    return f"{value:g}"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # 支持命令行覆盖，便于同一套代码在不同实验条件下复用。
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

    mode_overridden = args.mode is not None
    sigma_overridden = args.sigma is not None
    lambda_overridden = args.consistency_lambda is not None

    if mode_overridden:
        config.experiment.mode = args.mode
    if sigma_overridden:
        config.experiment.sigma = args.sigma
    if lambda_overridden:
        config.experiment.consistency_lambda = args.consistency_lambda

    if config.experiment.mode not in _SUPPORTED_MODES:
        raise ValueError(
            "This training entry supports mode in {'baseline', 'noise_only', 'noise_consistency'}. "
            f"Got mode={config.experiment.mode}"
        )
    if config.experiment.sigma < 0:
        raise ValueError(f"experiment.sigma must be >= 0, got {config.experiment.sigma}")
    if config.experiment.consistency_lambda < 0:
        raise ValueError(
            f"experiment.consistency_lambda must be >= 0, got {config.experiment.consistency_lambda}"
        )

    if args.experiment_name is not None:
        config.experiment.name = args.experiment_name
    elif mode_overridden or sigma_overridden or lambda_overridden or resolution_overridden or input_size_overridden:
        sigma_name = _format_float_for_name(config.experiment.sigma)
        lambda_name = _format_float_for_name(config.experiment.consistency_lambda)
        if config.experiment.mode == "noise_consistency":
            config.experiment.name = (
                f"noise_consistency_res{config.data.resolution}_sigma{sigma_name}_lambda{lambda_name}"
            )
        elif config.experiment.mode == "noise_only":
            config.experiment.name = f"noise_only_res{config.data.resolution}_sigma{sigma_name}"
        else:
            config.experiment.name = f"baseline_resnetrs50_res{config.data.resolution}"

    if args.run_test_after_train is not None:
        config.evaluate.run_test_after_train = args.run_test_after_train.lower() == "true"

    set_seed(config.experiment.seed)
    device = resolve_device(config.train.device)
    use_amp = bool(config.train.amp and device.type == "cuda")

    exp_dir = create_experiment_dir(config.experiment.output_root, config.experiment.name)
    save_config(config, exp_dir / "configs" / "config_resolved.yaml")

    print(f"[Info] Experiment directory: {exp_dir.resolve()}")
    print(f"[Info] Device: {device}")
    print(f"[Info] AMP: {use_amp}")

    # 严格使用既定 train/val/test 划分，不在代码中重新划分数据。
    data_bundle = build_dataloaders(config)
    print(f"[Info] Classes ({len(data_bundle.class_names)}): {data_bundle.class_names}")
    print(f"[Info] Class mapping: {data_bundle.class_to_idx}")

    model, backend = build_model(
        backbone_name=config.model.backbone,
        num_classes=config.data.num_classes,
        pretrained=config.model.pretrained,
        allow_fallback=config.model.allow_fallback,
    )
    model = model.to(device)
    print(f"[Info] Model backend: {backend}")

    criterion = build_criterion(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.train.epochs,
        eta_min=config.train.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    best_f1 = float("-inf")
    # best 始终按验证集 macro-f1 选择，和实验规则保持一致。
    best_ckpt_path = exp_dir / "checkpoints" / "best_by_val_macro_f1.pth"
    history = []

    for epoch in range(1, config.train.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=data_bundle.loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            mode=config.experiment.mode,
            sigma=config.experiment.sigma,
            consistency_lambda=config.experiment.consistency_lambda,
            mean=config.data.mean,
            std=config.data.std,
        )
        val_metrics = evaluate(
            model=model,
            loader=data_bundle.loaders["val"],
            criterion=criterion,
            device=device,
            class_names=data_bundle.class_names,
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)

        print(
            f"[Epoch {epoch:03d}/{config.train.epochs:03d}] "
            f"train_loss={train_loss:.5f} "
            f"val_loss={val_metrics['loss']:.5f} "
            f"val_acc={val_metrics['accuracy']:.5f} "
            f"val_macro_f1={val_metrics['macro_f1']:.5f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "class_names": data_bundle.class_names,
                "model_backend": backend,
                "config": config.to_dict(),
            }
            torch.save(checkpoint, best_ckpt_path)
            save_eval_artifacts(
                metrics=val_metrics,
                class_names=data_bundle.class_names,
                output_dir=exp_dir / "metrics",
                prefix="best_val",
            )
            print(f"[Info] New best checkpoint saved at epoch {epoch}, val_macro_f1={best_f1:.5f}")

    save_history_csv(history, exp_dir / "metrics" / "train_val_history.csv")
    save_json(
        {
            "best_val_macro_f1": best_f1,
            "best_checkpoint": str(best_ckpt_path.resolve()),
            "selection_metric": "val_macro_f1",
        },
        exp_dir / "metrics" / "best_summary.json",
    )

    if not config.evaluate.run_test_after_train:
        print("[Info] Skip test evaluation after training (evaluate.run_test_after_train=False).")
        return

    if not best_ckpt_path.exists():
        raise FileNotFoundError("Best checkpoint not found after training.")

    # test 仅用于最终评估，不参与本轮参数筛选。
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(
        model=model,
        loader=data_bundle.loaders["test"],
        criterion=criterion,
        device=device,
        class_names=data_bundle.class_names,
    )
    save_eval_artifacts(
        metrics=test_metrics,
        class_names=data_bundle.class_names,
        output_dir=exp_dir / "metrics",
        prefix="test",
    )

    print(
        "[Test] "
        f"loss={test_metrics['loss']:.5f}, "
        f"accuracy={test_metrics['accuracy']:.5f}, "
        f"macro_f1={test_metrics['macro_f1']:.5f}"
    )


if __name__ == "__main__":
    main()
