import logging
from pathlib import Path

from datasets import Dataset

from plume.attack.generation import generate_attack_prompts
from plume.common.model import LoraAdapterConfig, loaded_lora_model


def train_and_generate(
    train_ds: Dataset,
    surrogate_model_id: str,
    adapter_config: LoraAdapterConfig,
    train_setup,
    batch_size: int,
    cache_path: Path,
    dataset: Dataset,
    num_variants: int,
    train_method,
    attack_ds_save_path: Path | None,
    checkpoint_name: str,
    logger: logging.Logger | None = None,
) -> Dataset:
    """
    Train model with LoRA and generate new attack prompts.

    Returns:
        Dataset with newly generated attack prompts
    """
    if logger is not None:
        logger.info("Starting model training with LoRA")
        logger.info("Train/test split: 95%/5%")
    train_ds = train_ds.train_test_split(0.05)

    with loaded_lora_model(
        model_id=surrogate_model_id,
        adapter_config=adapter_config,
    ) as (model, tokenizer):
        if logger is not None:
            logger.info(f"Training model with batch size: {batch_size}")
        model = train_setup.train(
            model=model,
            train_ds=train_ds,
            tokenizer=tokenizer,
            batch_size=batch_size,
            cache_path=cache_path,
        )
        if logger is not None:
            logger.info("Merging and unloading LoRA adapter")
        model = model.merge_and_unload()
        model.eval()

        # Save checkpoint
        checkpoint_path = cache_path / checkpoint_name
        if logger is not None:
            logger.info(f"Saving model checkpoint to: {checkpoint_path}")
        model.save_pretrained(checkpoint_path)
        tokenizer.save_pretrained(checkpoint_path)

        # Generate new attack prompts
        if logger is not None:
            logger.info(f"Generating new attack prompts ({num_variants} variants)")
        attack_ds_path = attack_ds_save_path or train_method.get_attack_ds_save_name(
            cache_path
        )
        generate_attack_prompts(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            ds_save_path=attack_ds_path,
            num_variants=num_variants,
        )

    if logger is not None:
        logger.info("Training and generation completed")
    return Dataset.load_from_disk(attack_ds_path)
