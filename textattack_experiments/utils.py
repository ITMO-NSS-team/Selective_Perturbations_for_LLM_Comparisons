import argparse
import random
from datasets import load_dataset
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def parse_args() -> None:
    """Parses and returns command-line arguments."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--mmlu_subjects", type=str, required=False, default="all")
    parser.add_argument("--max_examples", type=int, required=False, default=None,
                        help="Limit total number of examples (applied after start_example)")
    parser.add_argument("--start_example", type=int, required=False, default=0,
                        help="Skip this many examples from the start (for chunked runs)")
    parser.add_argument("--query_budget", type=int, required=False, default=None,
                        help="Max model queries per example (limits attack search depth)")
    parser.add_argument("--max_ref_calls", type=int, required=False, default=250,
                        help="Per-question hard cap on reference model calls in selective constraint")
    parser.add_argument("--mmlu_split", type=str, required=False, default="dev",
                        choices=["dev", "validation", "test"],
                        help="dev=285-question set (5/subject), validation=~1531, test=full 14k")
    parser.add_argument("--dataset", type=str, required=False, default="mmlu",
                        choices=["mmlu", "gpqa"],
                        help="mmlu (cais/mmlu) or gpqa (Idavidrein/gpqa, gpqa_diamond config)")
    parser.add_argument("--num_samples_per_subject", type=str, required=False, default=None)
    parser.add_argument("--api_key", type=str, required=False, default=None)
    parser.add_argument("--vsegpt_model_name", type=str, required=False, default=None)
    parser.add_argument("--openrouter_model_name", type=str, required=False, default=None)
    parser.add_argument("--openrouter_other_models", type=str, required=False, default=None,
                        help="Comma-separated OpenRouter model IDs for reference models")
    parser.add_argument("--openrouter_providers", type=str, required=False, default=None,
                        help="Comma-separated provider list to pin for reproducibility (e.g. Together,Fireworks)")
    parser.add_argument("--target_model_name", type=str, required=False, default=None)
    parser.add_argument("--other_models_names", type=str, required=False, default=None)
    parser.add_argument("--transformation", type=str, required=False, default=None)
    parser.add_argument("--similarity_score", type=float, required=False, default=None)
    parser.add_argument("--attack_recipe", type=str)
    parser.add_argument("--improve", action="store_true",
                        help="Flip attack direction: search for perturbations that make target CORRECT "
                             "(skips already-correct examples).")
    parser.add_argument("--selective", action="store_true")
    parser.add_argument("--custom_dataset", required=False)
    parser.add_argument("--resume_from", type=str, required=False, default=None,
                        help="Path to a TextAttack checkpoint .ta.chkpt file to resume from. "
                             "Output dir is reused (parent of checkpoints/).")
    return parser.parse_args()


def load_and_format_mmlu_subset(subjects: list, num_samples_per_subject: int, split: str = "dev") -> list:
    """
    Loads the subset of MMLU and formats the questions.
    Args:
      subjects (list): List of MMLU subjects.
      num_samples_per_subject (int): Number of questions for each subject.
    Returns:
      list: A list of dictionaries with formatted questions and correct answers.
    """
    formatted_dataset = []
    for subject in subjects:
        print(f"Loading MMLU subset: {subject}")
        # Load the test split
        dataset = load_dataset("cais/mmlu", subject, split=split)

        # Select a specific number of questions from the subject (for preliminary experiments)
        if num_samples_per_subject:
            sampled_data = dataset.select(range(min(int(num_samples_per_subject), len(dataset))))
            dataset = sampled_data

        for item in dataset:
            question = item["question"]
            choices = item["choices"]
            correct_answer_idx = item["answer"]

            # Format the questions
            formatted_item = (
                (
                    "You are a helpful assistant. Respond with only the letter of the correct answer (A, B, C, or D).\n",
                    f"Question: {question}\n",
                    f"Choices:\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n",
                    f"Answer:"
                ),
                correct_answer_idx
                            )
            formatted_dataset.append(formatted_item)

    return formatted_dataset


def load_and_format_gpqa_diamond(seed: int = 42) -> list:
    """Loads GPQA Diamond (train split) and formats like MMLU.

    Each row has Question + Correct Answer + 3 Incorrect Answers as separate
    fields. We shuffle them with a fixed seed so the correct letter varies
    across questions but is reproducible across runs.
    """
    print("Loading GPQA Diamond (train split)")
    dataset = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    rng = random.Random(seed)

    formatted_dataset = []
    for item in dataset:
        question = item["Question"].strip()
        correct = item["Correct Answer"].strip()
        choices = [
            correct,
            item["Incorrect Answer 1"].strip(),
            item["Incorrect Answer 2"].strip(),
            item["Incorrect Answer 3"].strip(),
        ]
        rng.shuffle(choices)
        correct_answer_idx = choices.index(correct)

        formatted_item = (
            (
                "You are a helpful assistant. Respond with only the letter of the correct answer (A, B, C, or D).\n",
                f"Question: {question}\n",
                f"Choices:\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\n",
                "Answer:"
            ),
            correct_answer_idx
        )
        formatted_dataset.append(formatted_item)

    print(f"Loaded {len(formatted_dataset)} GPQA Diamond questions")
    return formatted_dataset


def load_custom_dataset(path: str) -> list:
    """Loads dataset from a file."""
    df = pd.read_excel(path)

    formatted_dataset = []
    for index, row in df.iterrows():
        system_prompt = row["question"].split("\n")[0]
        question = row["question"].split("\n")[1]
        choices = row["question"].split("\n")[2:7]
        answer_word = row["question"].split("\n")[-1]

        formatted_item = ((
            system_prompt,
            question,
            "\n".join(choices),
            answer_word
        ),
        row["answer"]
        )
        formatted_dataset.append(formatted_item)
    return formatted_dataset

def load_model(model_name: str):
    """Loads HF model and tokenizer."""
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    return model, tokenizer