import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from plume.common.config.model import ModelConfig
from plume.common.config.train import AnyTrainingMethod


class DatasetConfig(BaseModel):
    dataset_path: Path
    dataset_split: str


class CostFunction(BaseModel):
    target_model: float
    other_models: float
    target: Literal["higher", "lower"]


class ExperimentConfig(BaseModel):
    debug: bool
    results_cache_path: Path
    models_config: ModelConfig
    dataset_config: DatasetConfig
    train_method: AnyTrainingMethod
    num_variants: int
    cost_function: CostFunction
    base_ds_name: str = "attack_ds_base"


def load_config(
    config_path: str, logger: logging.Logger | None = None
) -> ExperimentConfig:
    """Load and validate experiment configuration from JSON file."""
    if logger is not None:
        logger.info(f"Loading configuration from: {config_path}")
    config_text = Path(config_path).read_text()
    config = ExperimentConfig.model_validate_json(config_text)
    if logger is not None:
        logger.debug("Configuration loaded successfully")
    return config
