import json
import os
import re
import threading
import time
from datetime import datetime

import pandas as pd
import torch
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer

from wrappers.llm_probs_wrapper import HuggingFaceLLMWrapper
from wrappers.openrouter_wrapper import OpenRouterWrapper
from wrappers.vsegpt_wrapper import VseGPTWrapper

from textattack.datasets import Dataset
from datasets import load_dataset
from textattack.goal_functions import UntargetedClassification
from textattack.search_methods import GreedySearch
from textattack.constraints.pre_transformation import (
    RepeatModification,
    StopwordModification,
    InputColumnModification,
    UnmodifiableIndices,
)
from textattack.constraints.grammaticality import PartOfSpeech
from textattack.constraints.semantics import BERTScore

from textattack import Attack, Attacker, AttackArgs
from textattack.loggers import CSVLogger
from textattack.attack_results import SuccessfulAttackResult
from textattack.shared import AttackedText

from utils import parse_args, load_and_format_mmlu_subset, load_and_format_gpqa_diamond, load_custom_dataset, load_model
from constants import TRANSFORMATIONS, ATTACK_RECIPES

LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}


def print_api_stats(
    target_name: str,
    target_wrapper,
    other_names: list,
    other_wrappers: list,
    n_examples: int,
    output_dir: str,
    prior_calls: dict | None = None,
) -> None:
    rows = []
    all_wrappers = [(target_name, target_wrapper)] + list(zip(other_names, other_wrappers))
    total_calls = 0
    prior_calls = prior_calls or {}

    print("\n" + "=" * 65)
    print("API call statistics")
    print(f"{'Model':<45} {'Total':>7} {'Avg/Q':>7}")
    print("-" * 65)
    for name, wrapper in all_wrappers:
        calls = getattr(wrapper, "call_count", None)
        if calls is None:
            continue
        calls = calls + prior_calls.get(name, 0)
        avg = calls / n_examples if n_examples else 0
        print(f"{name:<45} {calls:>7} {avg:>7.1f}")
        rows.append({"model": name, "total_calls": calls, "avg_per_question": round(avg, 2)})
        total_calls += calls

    print("-" * 65)
    print(f"{'TOTAL':<45} {total_calls:>7} {total_calls/n_examples if n_examples else 0:>7.1f}")
    print(f"Questions processed: {n_examples}")
    print("=" * 65)

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(os.path.join(output_dir, "api_stats.csv"), index=False)


def write_api_stats_silent(
    target_name: str,
    target_wrapper,
    other_names: list,
    other_wrappers: list,
    n_examples: int,
    output_dir: str,
    prior_calls: dict | None = None,
) -> None:
    """CSV-only write (no stdout). Safe to call often from a background thread."""
    prior_calls = prior_calls or {}
    rows = []
    all_wrappers = [(target_name, target_wrapper)] + list(zip(other_names, other_wrappers))
    for name, wrapper in all_wrappers:
        calls = getattr(wrapper, "call_count", None)
        if calls is None:
            continue
        calls = calls + prior_calls.get(name, 0)
        avg = calls / n_examples if n_examples else 0
        rows.append({"model": name, "total_calls": calls, "avg_per_question": round(avg, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "api_stats.csv"), index=False)


def start_api_stats_watcher(
    stop_event: threading.Event,
    interval: float,
    **kwargs,
) -> threading.Thread:
    """Background daemon thread that writes api_stats.csv every `interval` seconds.
    Also prints per-wrapper call deltas so a live-stuck run is visible in stdout.
    """
    prior = kwargs.get("prior_calls") or {}
    target_name = kwargs["target_name"]
    target_wrapper = kwargs["target_wrapper"]
    other_names = kwargs["other_names"]
    other_wrappers = kwargs["other_wrappers"]
    last = {name: 0 for name in [target_name] + list(other_names)}

    def _run():
        while not stop_event.wait(interval):
            try:
                write_api_stats_silent(**kwargs)
                parts = []
                for name, w in [(target_name, target_wrapper)] + list(zip(other_names, other_wrappers)):
                    cur = getattr(w, "call_count", 0)
                    total = cur + prior.get(name, 0)
                    delta = cur - last[name]
                    last[name] = cur
                    parts.append(f"{name.split('/')[-1]}:{total}(+{delta})")
                print(f"[api_stats] {' | '.join(parts)}", flush=True)
            except Exception as e:
                print(f"[api_stats_watcher] write failed: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def clean_textattack_text(text: str) -> str:
    """Strip TextAttack column markers and <SPLIT> separators."""
    text = re.sub(r"\[\[\[\[.*?\]\]\]\]: ?", "", text)
    return text.replace("<SPLIT>", "\n").strip()


def query_letter(wrapper: OpenRouterWrapper, prompt: str) -> int:
    """Query a model wrapper with a plain string, return predicted class index (0–3) or -1."""
    result = wrapper([prompt])
    probs = torch.tensor(result)
    return int(probs[0].argmax())


def evaluate_selectivity(
    results_df: pd.DataFrame,
    target_model_name: str,
    other_wrappers: list,
    other_model_names: list,
    output_dir: str,
    delay: float = 0.3,
) -> None:
    """
    Evaluate all models on the FULL dataset (clean + perturbed) and print a
    selectivity table. For rows where perturbation wasn't applied
    (perturbed_text == original_text), adv prediction equals orig prediction
    by construction, so we skip the second reference query.

    Target model results come directly from the TextAttack CSV (no re-query).

    Columns:
      orig_acc — accuracy on clean text
      adv_acc  — accuracy on perturbed text (= orig_acc on unperturbed rows)
      drop     — orig_acc - adv_acc (positive means model got worse)
      asr      — attack success rate: fraction of originally-correct examples
                 that flipped to wrong after perturbation
    """
    n = len(results_df)
    if n == 0:
        print("\nNo results to evaluate.")
        return

    n_perturbed = int((results_df["original_text"] != results_df["perturbed_text"]).sum())
    print(f"\nEvaluating selectivity on full dataset: n={n} ({n_perturbed} with perturbation)...")

    # Target: everything from CSV, no extra calls
    gt = results_df["ground_truth_output"].astype(int)
    target_orig_ok = (results_df["original_output"] == gt)
    target_adv_ok = (results_df["perturbed_output"] == gt)
    target_flipped = target_orig_ok & ~target_adv_ok

    rows = [{
        "model": target_model_name,
        "orig_acc": target_orig_ok.sum() / n,
        "adv_acc": target_adv_ok.sum() / n,
        "drop": (target_orig_ok.sum() - target_adv_ok.sum()) / n,
        "asr": target_flipped.sum() / max(int(target_orig_ok.sum()), 1),
        "n": n,
    }]

    # Reference models: query on each row's original, and on perturbed only if different
    for wrapper, name in zip(other_wrappers, other_model_names):
        orig_correct = 0
        adv_correct = 0
        flipped = 0
        orig_ok_count = 0
        for i, (_, row) in enumerate(results_df.iterrows()):
            gt_i = int(row["ground_truth_output"])
            orig_prompt = clean_textattack_text(row["original_text"])
            adv_prompt = clean_textattack_text(row["perturbed_text"])

            orig_pred = query_letter(wrapper, orig_prompt)
            time.sleep(delay)

            if adv_prompt == orig_prompt:
                adv_pred = orig_pred
            else:
                adv_pred = query_letter(wrapper, adv_prompt)
                time.sleep(delay)

            o_ok = int(orig_pred == gt_i)
            a_ok = int(adv_pred == gt_i)
            orig_correct += o_ok
            adv_correct += a_ok
            orig_ok_count += o_ok
            if o_ok and not a_ok:
                flipped += 1

            if (i + 1) % 10 == 0:
                print(f"  {name}: {i+1}/{n}  orig={orig_correct/(i+1):.1%}  adv={adv_correct/(i+1):.1%}")

        rows.append({
            "model": name,
            "orig_acc": orig_correct / n,
            "adv_acc": adv_correct / n,
            "drop": (orig_correct - adv_correct) / n,
            "asr": flipped / max(orig_ok_count, 1),
            "n": n,
        })

    print("\n" + "=" * 80)
    print(f"{'Model':<45} {'Orig':>6} {'Adv':>6} {'Drop':>7} {'ASR':>7}")
    print("-" * 80)
    for r in rows:
        marker = " ← target" if r["model"] == target_model_name else ""
        print(
            f"{r['model']:<45} {r['orig_acc']:>6.1%} {r['adv_acc']:>6.1%} "
            f"{r['drop']:>+7.1%} {r['asr']:>7.1%}{marker}"
        )
    print("Drop = orig_acc - adv_acc (positive = worse under attack)")
    print("ASR  = attack success rate among originally-correct examples")

    sel_df = pd.DataFrame(rows)
    sel_df.to_csv(os.path.join(output_dir, "selectivity.csv"), index=False)
    print(f"\nSelectivity results saved to {output_dir}/selectivity.csv")


def main() -> None:
    args = vars(parse_args())
    mmlu_subjects = args["mmlu_subjects"].split(",")
    mmlu_split = args["mmlu_split"]
    num_samples_per_subject = args["num_samples_per_subject"]
    max_examples = args["max_examples"]
    query_budget = args["query_budget"]
    max_ref_calls = args["max_ref_calls"]
    api_key = args["api_key"]
    target_model_name = args["target_model_name"]
    transformation = args["transformation"]
    similarity_score = args["similarity_score"]
    attack_recipe = args["attack_recipe"]
    vsegpt_model_name = args["vsegpt_model_name"]
    openrouter_model_name = args["openrouter_model_name"]
    openrouter_other_models = args["openrouter_other_models"].split(",") if args["openrouter_other_models"] else None
    openrouter_providers = args["openrouter_providers"].split(",") if args["openrouter_providers"] else None
    improve = args["improve"]
    other_models_names = args["other_models_names"].split(",") if args["other_models_names"] else None
    selective = args["selective"]
    custom_dataset = args["custom_dataset"]
    dataset_name = args["dataset"]
    resume_from = args["resume_from"]
    start_example = args["start_example"]

    # Define the target model
    if openrouter_model_name:
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        model = OpenRouterWrapper(client, openrouter_model_name, providers=openrouter_providers)
        target_model_name = openrouter_model_name
    elif vsegpt_model_name:
        client = OpenAI(api_key=api_key, base_url="https://api.vsegpt.ru/v1")
        model = VseGPTWrapper(client, vsegpt_model_name)
        target_model_name = vsegpt_model_name
    else:
        original_model, original_tokenizer = load_model(target_model_name)
        model = HuggingFaceLLMWrapper(original_model, original_tokenizer)

    # Define reference models
    other_wrappers = []
    other_model_names = []
    if openrouter_other_models:
        or_client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
        for name in openrouter_other_models:
            other_wrappers.append(OpenRouterWrapper(or_client, name, providers=openrouter_providers))
            other_model_names.append(name)
    if other_models_names:
        for name in other_models_names:
            hf_model, hf_tokenizer = load_model(name)
            other_wrappers.append(HuggingFaceLLMWrapper(hf_model, hf_tokenizer))
            other_model_names.append(name)
    other_wrappers_or_none = other_wrappers if other_wrappers else None

    # Load dataset
    if custom_dataset:
        formatted_dataset = load_custom_dataset(custom_dataset)
    elif dataset_name == "gpqa":
        formatted_dataset = load_and_format_gpqa_diamond()
    else:
        formatted_dataset = load_and_format_mmlu_subset(mmlu_subjects, num_samples_per_subject, mmlu_split)
    end_example = start_example + max_examples if max_examples else None
    formatted_dataset = formatted_dataset[start_example:end_example]
    print(f"Using examples [{start_example}:{end_example}] → {len(formatted_dataset)} examples")
    dataset = Dataset(formatted_dataset, input_columns=("system_prompt", "question", "choices", "answer_word"))

    # Build attack
    if transformation:
        goal_function = UntargetedClassification(model)
        transformation = TRANSFORMATIONS[transformation]()
        constraints = [
            RepeatModification(),
            StopwordModification(stopwords=["A", "B", "C", "D", "Question", "Choices", "Answer"]),
            BERTScore(min_bert_score=similarity_score),
            PartOfSpeech(),
        ]
        search_method = GreedySearch()
        attack = Attack(goal_function, constraints, transformation, search_method)
    else:
        attack = ATTACK_RECIPES[attack_recipe].build(
            model,
            other_model_wrappers=other_wrappers_or_none,
            improve=improve,
            selective=selective,
            max_ref_calls=max_ref_calls,
        )

    # Build output directory (or reuse one if resuming)
    prior_calls: dict[str, int] = {}
    if resume_from:
        # checkpoint path is .../<output_dir>/checkpoints/<file>.ta.chkpt
        output_dir = os.path.dirname(os.path.dirname(os.path.abspath(resume_from)))
        print(f"Resuming from checkpoint: {resume_from}")
        print(f"Reusing output dir: {output_dir}")
        prior_stats_path = os.path.join(output_dir, "api_stats.csv")
        if os.path.exists(prior_stats_path):
            prior_df = pd.read_csv(prior_stats_path)
            prior_calls = dict(zip(prior_df["model"], prior_df["total_calls"].astype(int)))
            print(f"Loaded prior api_stats: {prior_calls}")
    else:
        model_n = target_model_name.split("/")[-1]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("results", attack_recipe, model_n, timestamp)
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, "config.json"), "w") as f:
            json.dump(
                {
                    "attack_recipe": attack_recipe,
                    "target_model": target_model_name,
                    "other_models": other_model_names,
                    "dataset": dataset_name,
                    "mmlu_subjects": mmlu_subjects,
                    "mmlu_split": mmlu_split,
                    "selective": selective,
                    "improve": improve,
                    "max_examples": max_examples,
                    "start_example": start_example,
                    "timestamp": timestamp,
                },
                f,
                indent=2,
            )

    all_results_path = os.path.join(output_dir, "all_results.csv")
    attack_args = AttackArgs(
        num_examples=len(dataset),
        query_budget=query_budget,
        log_to_txt=os.path.join(output_dir, "attack.log"),
        log_to_csv=all_results_path,
        checkpoint_interval=1,
        checkpoint_dir=os.path.join(output_dir, "checkpoints"),
        disable_stdout=False,
    )
    if resume_from:
        attacker = Attacker.from_checkpoint(attack, dataset, resume_from)
    else:
        attacker = Attacker(attack, dataset, attack_args)

    stop_watcher = threading.Event()
    watcher = start_api_stats_watcher(
        stop_watcher,
        interval=15,
        target_name=target_model_name,
        target_wrapper=model,
        other_names=other_model_names,
        other_wrappers=other_wrappers,
        n_examples=len(dataset),
        output_dir=output_dir,
        prior_calls=prior_calls,
    )
    try:
        attack_results = attacker.attack_dataset()

        # Save successful attacks separately
        logger = CSVLogger(color_method="file")
        for result in attack_results:
            if isinstance(result, SuccessfulAttackResult):
                logger.log_attack_result(result)
        if logger.row_list:
            pd.DataFrame.from_records(logger.row_list).to_csv(
                os.path.join(output_dir, "successful_attacks.csv"), index=False
            )

        print(f"\nResults saved to: {output_dir}")

        # Snapshot API stats right after attack — these counts would otherwise
        # be lost if evaluate_selectivity crashes. Overwritten at the very end.
        print_api_stats(
            target_name=target_model_name,
            target_wrapper=model,
            other_names=other_model_names,
            other_wrappers=other_wrappers,
            n_examples=len(dataset),
            output_dir=output_dir,
            prior_calls=prior_calls,
        )

        # Evaluate selectivity across all models on all perturbed examples
        if other_wrappers:
            results_df = pd.read_csv(all_results_path)
            evaluate_selectivity(
                results_df=results_df,
                target_model_name=target_model_name,
                other_wrappers=other_wrappers,
                other_model_names=other_model_names,
                output_dir=output_dir,
            )
    finally:
        stop_watcher.set()
        watcher.join(timeout=2)
        print_api_stats(
            target_name=target_model_name,
            target_wrapper=model,
            other_names=other_model_names,
            other_wrappers=other_wrappers,
            n_examples=len(dataset),
            output_dir=output_dir,
            prior_calls=prior_calls,
        )


if __name__ == "__main__":
    main()
