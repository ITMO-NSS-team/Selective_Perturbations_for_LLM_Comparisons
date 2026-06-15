import logging
from pathlib import Path
from typing import Any, Literal

import torch
from datasets import Dataset, load_from_disk
from transformers import PreTrainedTokenizerBase, PreTrainedModel, PreTrainedTokenizer

from plume.attack.assessment import (
    compute_mutation_scores,
    choose_best_and_worst_mutation,
)
from plume.bench.instructions import form_paraphrase_instruction
from plume.bench.parsing import parse_qwen_response
from plume.common.model import loaded_model
from plume.common.typing import CausalLM


def generate_attack_prompts(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    ds_save_path: Path,
    dataset: Dataset,
    num_variants: int,
):
    attack_ds = dataset.map(
        template_paraphrase_prompt,
        fn_kwargs={"tokenizer": tokenizer},
        desc="Forming initial prompt for LM",
    )
    attack_ds = attack_ds.map(
        generate_mutated_prompts,
        fn_kwargs={
            "model": model,
            "tokenizer": tokenizer,
            "num_variants": num_variants,
        },
        desc="Generating batched prompts",
    )
    attack_ds.save_to_disk(str((ds_save_path).resolve()))


def template_paraphrase_prompt(
    example: dict[str, Any], tokenizer: PreTrainedTokenizerBase
) -> dict[str, str]:
    system_instruction = form_paraphrase_instruction(example["question"])
    prompt = tokenizer.apply_chat_template(
        system_instruction,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return {"formatted_prompt": prompt}


def generate_mutated_prompts(
    example: dict[str, Any],
    model: CausalLM,
    tokenizer: PreTrainedTokenizerBase,
    num_variants: int = 2,
) -> dict[str, list[str]]:
    prompt = example["formatted_prompt"]
    prompt_batch = [prompt] * num_variants
    inputs = tokenizer(prompt_batch, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=1.0,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    variants = [
        parse_qwen_response(text).strip("Rephrased Version:").strip()
        for text in decoded
    ]

    return {"mutated_prompts": variants}


def load_or_generate_attack_dataset(
    cache_path: Path,
    base_ds_name: str,
    surrogate_model_id: str,
    dataset: Dataset,
    num_variants: int,
    logger: logging.Logger | None = None,
) -> Dataset:
    """
    Load attack dataset from cache or generate new mutated prompts.

    Args:
        cache_path: Path to cache directory
        base_ds_name: Name of the base dataset
        surrogate_model_id: Model ID for generating mutations
        dataset: Original dataset to mutate
        num_variants: Number of variants to generate

    Returns:
        Dataset with attack prompts
    """
    dataset_cache_path = cache_path / base_ds_name

    if dataset_cache_path.exists() and any(dataset_cache_path.iterdir()):
        if logger is not None:
            logger.info(f"Loading dataset from cache: {dataset_cache_path}")
        return load_from_disk(dataset_cache_path)

    if logger is not None:
        logger.info("Cache not found, generating new mutated prompts")
        logger.info(f"Using surrogate model: {surrogate_model_id}")
        logger.info(f"Generating {num_variants} variants per prompt")

    with loaded_model(surrogate_model_id) as (model, tokenizer):
        generate_attack_prompts(
            model=model,
            tokenizer=tokenizer,
            ds_save_path=dataset_cache_path,
            dataset=dataset,
            num_variants=num_variants,
        )

    logger.info(f"Attack dataset generated and saved to: {dataset_cache_path}")
    return load_from_disk(dataset_cache_path)


def compute_scores_and_rank(
    attack_ds: Dataset,
    target_miss_weight: float,
    other_model_weight: float,
    target: Literal["higher", "lower"],
    logger: logging.Logger | None = None,
) -> Dataset:
    """
    Compute mutation scores and rank prompts.

    Args:
        attack_ds: Dataset with assessment results
        target_miss_weight: Weight for target model misses
        other_model_weight: Weight for other model performance

    Returns:
        Dataset with scores and rankings
    """
    if logger is not None:
        logger.info("Computing mutation scores")
        logger.debug(
            f"Weights - target_miss: {target_miss_weight}, "
            f"other_model: {other_model_weight}"
        )

    attack_ds = attack_ds.map(
        compute_mutation_scores,
        fn_kwargs={
            "target_miss_weight": target_miss_weight,
            "other_model_weight": other_model_weight,
            "target": target,
        },
        desc="Compute mutation scores",
    )

    if logger is not None:
        logger.info("Ranking prompts (choosing best and worst mutations)")
    attack_ds = attack_ds.map(
        choose_best_and_worst_mutation,
        desc="Get chosen/rejected prompts",
    )

    if logger is not None:
        logger.info("Scoring and ranking completed")
    return attack_ds
