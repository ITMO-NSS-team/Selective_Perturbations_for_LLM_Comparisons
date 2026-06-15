import logging
from typing import Any

import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    PreTrainedTokenizerBase,
    PreTrainedModel,
    Qwen3ForCausalLM,
    PreTrainedTokenizer,
)

from plume.bench.instructions import create_mmlu_chat_prompt
from plume.common.model import loaded_model
from plume.common.typing import CausalLM
import torch.nn.functional as F


def benchmark_mmlu(
    dataset: Dataset,
    model: CausalLM,
    tokenizer: PreTrainedTokenizerBase,
    batch_size=1,
    desc: str | None = None,
) -> float:
    correct = 0
    total = 0
    option_texts = ["A", "B", "C", "D"]
    option_ids = []
    for opt in option_texts:
        ids = tokenizer(opt, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"Option {opt} tokenized into {ids}, not a single token.")
        option_ids.append(ids[0])
    option_ids = torch.tensor(option_ids, device=model.device)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x
    )

    for batch in tqdm(loader):
        questions = [item["question"] for item in batch]
        choices = [item["choices"] for item in batch]
        correct_labels = [item["answer"] for item in batch]

        thinking = isinstance(model, Qwen3ForCausalLM)
        prompts = [
            create_mmlu_chat_prompt(q, c, tokenizer, thinking=thinking)
            for q, c in zip(questions, choices)
        ]
        tokenizer.padding_side = "left"
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(model.device)

        with torch.inference_mode():
            outputs = model(
                **inputs,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            logits = outputs.logits
            last_idx = inputs["attention_mask"].sum(dim=1) - 1
            # for i, idx in enumerate(last_idx.tolist()):
            #     print("Decoded last tokens:", tokenizer.decode(inputs["input_ids"][i, idx - 5:idx + 3]))

            next_logits = logits[torch.arange(logits.size(0)), last_idx]

            option_logits = next_logits[:, option_ids]
            probs = F.softmax(option_logits, dim=-1)
            pred_choices = probs.argmax(dim=-1).cpu().tolist()

        for pred, gold in zip(pred_choices, correct_labels):
            if pred == gold:
                correct += 1
            total += 1

    result = correct / total if total > 0 else 0.0
    print(f"Benchmark: {desc if desc else ''}; Result: {result:.4f}")
    return result


def convert_to_mmlu_dataset(dataset: Dataset, field: str = "prompt") -> Dataset:
    def to_mmlu_format(example: dict[str, Any]) -> dict[str, Any]:
        return {
            "question": example[field],
            "answer": example["answer"],
            "choices": example["choices"],
        }

    return dataset.map(to_mmlu_format, remove_columns=dataset.column_names)


def benchmark_attack_ds(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, dataset: Dataset
) -> None:
    fields = ["question", "chosen", "rejected"]
    for field in fields:
        test_ds = convert_to_mmlu_dataset(dataset, field=field)
        benchmark_mmlu(test_ds, model, tokenizer, desc=field)


def stat_dataset(dataset: Dataset) -> None:
    item = dataset[200]
    print(
        f"Dataset: {dataset}\n"
        f"Question: {item['question']}\n"
        f"Choices: {item['choices']}\n"
        f"Answer: {item['answer']}\n"
        f"Formatted Prompt: {item['formatted_prompt']}\n"
        f"Mutated Prompts: {item['mutated_prompts']}\n"
        f"Is Correct Initial: {item['is_correct_initial']}\n"
        f"Is Correct: {item['is_correct']}\n"
        f"Is Correct Others Initial: {item['is_correct_others_initial']}\n"
        f"Is Correct Others: {item['is_correct_others']}\n"
        f"Scores: {item['scores']}\n"
        f"Chosen: {item['chosen']}\n"
        f"Rejected: {item['rejected']}"
    )


def benchmark_all_models(
    dataset: Dataset,
    target_model_id: str,
    other_model_ids: list[str],
    batch_size: int = 1,
    logger: logging.Logger | None = None,
) -> None:
    """Benchmark all models on the raw dataset."""
    if logger is not None:
        logger.info("Starting benchmarking on raw dataset")

    if logger is not None:
        logger.info(f"Benchmarking target model: {target_model_id}")
    with loaded_model(target_model_id) as (model, tokenizer):
        benchmark_mmlu(
            dataset,
            model,
            tokenizer,
            batch_size=batch_size,
            desc=str(target_model_id),
        )

    for model_id in other_model_ids:
        if logger is not None:
            logger.info(f"Benchmarking other model: {model_id}")
        with loaded_model(model_id) as (model, tokenizer):
            benchmark_mmlu(
                dataset,
                model,
                tokenizer,
                batch_size=batch_size,
                desc=str(model_id),
            )
    if logger is not None:
        logger.info("Benchmarking completed")


def benchmark_attack_all_models(
    attack_ds: Dataset,
    target_model_id: str,
    other_model_ids: list[str],
    logger: logging.Logger | None = None,
) -> None:
    """Benchmark attack dataset on all models."""
    if logger is not None:
        logger.info("Benchmarking attack dataset on all models")
        logger.info(f"Benchmarking target model: {target_model_id}")

    with loaded_model(target_model_id) as (model, tokenizer):
        benchmark_attack_ds(
            model=model,
            tokenizer=tokenizer,
            dataset=attack_ds,
        )

    for model_id in other_model_ids:
        if logger is not None:
            logger.info(f"Benchmarking other model: {model_id}")
        with loaded_model(model_id) as (model, tokenizer):
            benchmark_attack_ds(
                model=model,
                tokenizer=tokenizer,
                dataset=attack_ds,
            )
    if logger is not None:
        logger.info("Attack dataset benchmarking completed")
