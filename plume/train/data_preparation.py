import logging
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import PreTrainedTokenizer

from plume.bench.instructions import form_train_paraphrase_instruction


def tokenize_for_sft(
    item: dict[str, str], tokenizer: PreTrainedTokenizer
) -> dict[str, Any]:
    instruction = form_train_paraphrase_instruction(item["prompt"], item["bad"])
    prompt = tokenizer.apply_chat_template(
        instruction, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    tokenized = tokenizer(prompt, padding=True, truncation=True)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def prepare_training_dataset(
    attack_ds: Dataset,
    train_setup,
    save_path: Path,
    logger: logging.Logger | None = None,
) -> Dataset:
    """Prepare dataset for training by applying formatting."""
    if logger is not None:
        logger.info("Preparing training dataset")
    train_ds = attack_ds.map(
        train_setup.ds,
        remove_columns=attack_ds.column_names,
    )
    if logger is not None:
        logger.info(f"Saving training dataset to: {save_path}")
    train_ds.save_to_disk(save_path)
    if logger is not None:
        logger.debug(f"Training dataset size: {len(train_ds)}")
    return train_ds
