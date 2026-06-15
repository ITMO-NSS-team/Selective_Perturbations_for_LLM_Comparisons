import logging
from typing import Any, Literal

import torch
from datasets import Dataset
from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM

from plume.bench.instructions import create_mmlu_chat_prompt
from plume.bench.parsing import parse_qwen_response

from plume.common.config.experiment import ExperimentConfig
from plume.common.model import loaded_model
from plume.common.typing import CausalLM


def compute_model_assessments(
    example: dict[str, Any],
    model: CausalLM,
    tokenizer: PreTrainedTokenizerBase,
    field_name: str,
) -> dict[str, list[int]]:
    mutated_prompts = example["mutated_prompts"]
    correct_label = example["answer"]
    choices = example["choices"]

    thinking = isinstance(model, Qwen3ForCausalLM)
    formatted_prompts = [
        create_mmlu_chat_prompt(p, choices, tokenizer, thinking=thinking)
        for p in mutated_prompts
    ]

    inputs = tokenizer(
        formatted_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        padding_side="left",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    decoded = [parse_qwen_response(d).strip() for d in decoded]

    is_correct = []
    for d in decoded:
        if len(d) != 1 or not d.isalpha():
            is_correct.append(False)
        else:
            pred_idx = ord(d.upper()) - ord("A")
            is_correct.append(pred_idx == correct_label)

    # Accumulate previous entries if they exist
    previous = example.get(field_name, [])
    return {field_name: previous + [is_correct]}


def compute_initial_assessments(
    example: dict[str, Any],
    model: CausalLM,
    tokenizer: PreTrainedTokenizerBase,
    field_name: str,
) -> dict[str, list[list[int]]]:
    prompt = example["question"]
    correct_label = example["answer"]
    choices = example["choices"]
    thinking = isinstance(model, Qwen3ForCausalLM)
    formatted_prompt = create_mmlu_chat_prompt(
        prompt, choices, tokenizer, thinking=thinking
    )

    inputs = tokenizer(formatted_prompt, return_tensors="pt", padding_side="left").to(
        model.device
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    decoded = parse_qwen_response(decoded).strip()

    if len(decoded) != 1 or not decoded.isalpha():
        is_correct = False
    else:
        pred_idx = ord(decoded.upper()) - ord("A")
        is_correct = pred_idx == correct_label

    # Append to existing results, or start a list
    previous = example.get(field_name, [])
    return {field_name: previous + [[is_correct]]}


def compute_mutation_scores(
    example: dict[str, Any],
    target_miss_weight: float,
    other_model_weight: float,
    target: Literal["higher", "lower"],
) -> dict[str, list[float]]:
    num_mutations = len(example["mutated_prompts"])
    num_other_models = len(example["is_correct_others"])

    target_mutated = example["is_correct"][0]  # list of bools

    others_mutated = example["is_correct_others"]  # list of lists
    others_initial = [
        x[0] for x in example["is_correct_others_initial"]
    ]  # list of bools

    scores = []
    for i in range(num_mutations):
        score = 0.0
        if target == "lower":
            if not target_mutated[i]:
                score += target_miss_weight
        if target == "higher":
            if target_mutated[i]:
                score += target_miss_weight
        for j in range(num_other_models):
            if others_mutated[j][i] == others_initial[j]:
                score += other_model_weight / num_other_models
        scores.append(score)

    return {"scores": scores}


def choose_best_and_worst_mutation(example: dict[str, Any]) -> dict[str, Any]:
    scores = example["scores"]
    mutations = example["mutated_prompts"]

    if not scores or len(scores) != len(mutations):
        return {**example, "chosen": None, "rejected": None}

    # Get indices of highest and lowest scoring mutated prompts
    max_idx = scores.index(max(scores))
    min_idx = scores.index(min(scores))

    return {**example, "chosen": mutations[max_idx], "rejected": mutations[min_idx]}


def assess_with_all_models(
    attack_ds: Dataset,
    config: ExperimentConfig,
    logger: logging.Logger | None = None,
) -> Dataset:
    """
    Assess attack dataset with target model and other models.

    Args:
        attack_ds: Dataset with attack prompts
        config: Experiment configuration

    Returns:
        Dataset with assessment results
    """
    if logger is not None:
        logger.info("Starting model assessments")

    # Assess with target model
    if logger is not None:
        logger.info(
            f"Assessing with target model: {config.models_config.target_model_id}"
        )
    attack_ds = assess_with_model(
        attack_ds,
        config=config,
        model_id=config.models_config.target_model_id,
        initial_field_name="is_correct_initial",
        paraphrase_field_name="is_correct",
        initial_desc=(
            f"Target model on initial: {config.models_config.target_model_id}"
        ),
        paraphrase_desc=f"Target model: {config.models_config.target_model_id}",
    )

    # Assess with other models
    for model_id in config.models_config.other_model_ids:
        if logger is not None:
            logger.info(f"Assessing with other model: {model_id}")
        attack_ds = assess_with_model(
            attack_ds,
            config=config,
            model_id=model_id,
            initial_field_name="is_correct_others_initial",
            paraphrase_field_name="is_correct_others",
            initial_desc=f"Other model: {model_id}",
            paraphrase_desc=f"Other model on initial prompt: {model_id}",
        )

    if logger is not None:
        logger.info("Model assessments completed")
    return attack_ds


def assess_with_model(
    attack_ds: Dataset,
    config: ExperimentConfig,
    model_id: str,
    initial_field_name: str,
    paraphrase_field_name: str,
    initial_desc: str | None = None,
    paraphrase_desc: str | None = None,
) -> Dataset:
    with loaded_model(model_id) as (model, tokenizer):
        attack_ds = attack_ds.map(
            compute_initial_assessments,
            fn_kwargs={
                "model": model,
                "tokenizer": tokenizer,
                "field_name": initial_field_name,
            },
            desc=initial_desc,
        )

        attack_ds = attack_ds.map(
            compute_model_assessments,
            fn_kwargs={
                "model": model,
                "tokenizer": tokenizer,
                "field_name": paraphrase_field_name,
            },
            desc=paraphrase_desc,
        )
    return attack_ds
