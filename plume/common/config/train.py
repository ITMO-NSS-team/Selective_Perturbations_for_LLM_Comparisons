from pathlib import Path
from typing import Literal, Annotated, Callable, Any

from datasets import DatasetDict
from pydantic import BaseModel, Field
from transformers import PreTrainedTokenizer, PreTrainedModel

from plume.train.dpo import format_for_dpo, train_dpo_base
from plume.train.sft import convert_to_sft_format, train_sft


class LoraConfig(BaseModel):
    rank: int
    alpha: int
    target_modules: str
    modules_to_save: list[str]
    dropout: float = 0.0
    bias: Literal["none", "all", "lora_only"] = "none"


class TrainConfig(BaseModel):
    method: str
    lora_config: LoraConfig

    def get_train_ds_save_name(self, cache_path: Path) -> Path:
        return cache_path / f"{self.method}_ds_train"

    def get_attack_ds_save_name(self, cache_path: Path) -> Path:
        return cache_path / f"{self.method}_ds_attack"


class SftConfig(TrainConfig):
    method: Literal["sft"] = "sft"
    batch_size: int


class DpoConfig(TrainConfig):
    method: Literal["dpo"] = "dpo"
    batch_size: int


AnyTrainingMethod = Annotated[SftConfig | DpoConfig, Field(discriminator="method")]


class TrainSetup(BaseModel):
    ds: Callable[[dict[str, Any]], dict[str, Any]]
    train: Callable[
        [PreTrainedModel, DatasetDict, PreTrainedTokenizer, int, Path], PreTrainedModel
    ]


sft_train_setup = TrainSetup(ds=convert_to_sft_format, train=train_sft)
dpo_train_setup = TrainSetup(ds=format_for_dpo, train=train_dpo_base)

CONFIG_TO_TRAIN_SETUP = {SftConfig: sft_train_setup, DpoConfig: dpo_train_setup}
