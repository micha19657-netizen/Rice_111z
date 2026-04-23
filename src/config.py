from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml
except ImportError as exc:  # pragma: no cover - import guard
    yaml = None
    _YAML_IMPORT_ERROR = exc
else:
    _YAML_IMPORT_ERROR = None


@dataclass
class ExperimentConfig:
    name: str = "baseline_resnetrs50_res224"
    output_root: str = "./experiments"
    seed: int = 42
    mode: str = "baseline"
    sigma: float = 0.0
    consistency_lambda: float = 0.0


@dataclass
class DataConfig:
    data_root: str = "D:/Python/RiceDataset"
    resolution: int = 224
    input_size: int = 224
    num_classes: int = 7
    class_names: List[str] = field(
        default_factory=lambda: [
            "0_Seedling",
            "1_Tillering",
            "2_Jointing",
            "3_Booting",
            "4_Heading",
            "5_Filling",
            "6_Maturity",
        ]
    )
    train_batch_size: int = 16
    val_batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class ModelConfig:
    backbone: str = "resnetrs50"
    pretrained: bool = True
    allow_fallback: bool = False


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    amp: bool = True
    device: str = "cuda"


@dataclass
class EvaluateConfig:
    run_test_after_train: bool = False


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        exp_raw = dict(raw.get("experiment", {}))
        # 兼容 YAML 中使用 lambda 作为键名的写法。
        if "lambda" in exp_raw and "consistency_lambda" not in exp_raw:
            exp_raw["consistency_lambda"] = exp_raw["lambda"]

        exp = ExperimentConfig(**exp_raw)
        data = DataConfig(**raw.get("data", {}))
        model = ModelConfig(**raw.get("model", {}))
        train = TrainConfig(**raw.get("train", {}))
        evaluate = EvaluateConfig(**raw.get("evaluate", {}))
        return cls(experiment=exp, data=data, model=model, train=train, evaluate=evaluate)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    if yaml is None:
        raise ImportError(
            "PyYAML is required to load config files. Install it with `pip install pyyaml`."
        ) from _YAML_IMPORT_ERROR

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config.from_dict(raw)


def save_config(config: Config, path: str | Path) -> None:
    if yaml is None:
        raise ImportError(
            "PyYAML is required to save config files. Install it with `pip install pyyaml`."
        ) from _YAML_IMPORT_ERROR

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False, allow_unicode=False)
