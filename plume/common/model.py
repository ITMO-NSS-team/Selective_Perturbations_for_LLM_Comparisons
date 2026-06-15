import logging
from typing import Generator, Literal

import torch
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)


from contextlib import contextmanager
import gc

from plume.common.typing import CausalLM


@contextmanager
def loaded_model(
    model_id: str, device: str = "cuda", torch_dtype: torch.dtype = torch.bfloat16
) -> Generator[tuple[CausalLM, PreTrainedTokenizerBase], None, None]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map=None
    ).to(device)
    tokenizer.pad_token = tokenizer.eos_token
    try:
        yield model, tokenizer
    finally:
        model = model.to("cpu")
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()


class LoraAdapterConfig(BaseModel):
    rank: int
    alpha: int
    dropout: float
    target_modules: str | list[str]
    bias: Literal["none", "all", "lora_only"]
    modules_to_save: list[str]


@contextmanager
def loaded_lora_model(
    model_id: str,
    adapter_config: LoraAdapterConfig,
    device: torch.device = torch.device("cuda"),
    torch_dtype: torch.dtype = torch.bfloat16,
) -> Generator[tuple[CausalLM, PreTrainedTokenizerBase], None, None]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = prepare_model_with_lora(
        model_id=model_id,
        adapter_config=adapter_config,
        device=device,
        torch_dtype=torch_dtype,
    )

    try:
        yield model, tokenizer
    finally:
        model = model.to("cpu")
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def prepare_model_with_lora(
    model_id: str,
    adapter_config: LoraAdapterConfig,
    device: torch.device,
    torch_dtype: torch.dtype,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=None,
    )
    lora_config = LoraConfig(
        r=adapter_config.rank,
        lora_alpha=adapter_config.alpha,
        target_modules=adapter_config.target_modules,
        lora_dropout=adapter_config.dropout,
        bias=adapter_config.bias,
        task_type="CAUSAL_LM",
        modules_to_save=adapter_config.modules_to_save,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    for param_name, param in model.named_parameters():
        if param.requires_grad:
            print(f"Training: {param_name}")
    model = model.to(device)
    return model


def create_lora_adapter_config(
    lora_config, logger: logging.Logger | None = None
) -> LoraAdapterConfig:
    """Create LoRA adapter configuration from train method config."""
    if logger is not None:
        logger.info("Creating LoRA adapter configuration")
        logger.debug(
            f"LoRA config - rank: {lora_config.rank}, "
            f"alpha: {lora_config.alpha}, dropout: {lora_config.dropout}"
        )

    return LoraAdapterConfig(
        rank=lora_config.rank,
        alpha=lora_config.alpha,
        dropout=lora_config.dropout,
        target_modules=lora_config.target_modules,
        bias=lora_config.bias,
        modules_to_save=lora_config.modules_to_save,
    )
