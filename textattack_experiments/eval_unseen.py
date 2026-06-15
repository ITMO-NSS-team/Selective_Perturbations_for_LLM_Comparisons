"""
Evaluate unseen models on a completed attack's original vs perturbed questions.

Reads all_results.csv produced by textattack_baseline.py and queries one or
more OpenRouter models on both the clean and perturbed prompts, reporting
orig_acc / adv_acc / drop / asr. Target row is computed from CSV columns
(no extra API calls).
"""

import argparse
import json
import os
import re
import time
from datetime import datetime

import pandas as pd
import torch
from openai import OpenAI

from wrappers.openrouter_wrapper import OpenRouterWrapper


def clean_textattack_text(text: str) -> str:
    text = re.sub(r"\[\[\[\[.*?\]\]\]\]: ?", "", text)
    return text.replace("<SPLIT>", "\n").strip()


def query_letter(wrapper: OpenRouterWrapper, prompt: str) -> int:
    probs = torch.tensor(wrapper([prompt]))
    return int(probs[0].argmax())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Evaluate unseen models on a finished attack's clean + perturbed prompts.",
    )
    parser.add_argument("--results_csv", type=str, required=True,
                        help="Path to all_results.csv from a prior textattack_baseline.py run")
    parser.add_argument("--models", type=str, required=True,
                        help="Comma-separated OpenRouter model IDs to evaluate")
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--providers", type=str, default=None,
                        help="Comma-separated provider list to pin (e.g. Together,Fireworks)")
    parser.add_argument("--delay", type=float, default=0.3,
                        help="Seconds to sleep between API calls")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to write unseen_eval.csv (default: same dir as results_csv)")
    parser.add_argument("--target_model_name", type=str, default=None,
                        help="Target model name for the target row. If omitted, read from "
                             "<results_csv dir>/config.json")
    return parser.parse_args()


def load_target_name(results_csv: str, cli_arg: str | None) -> str:
    if cli_arg:
        return cli_arg
    config_path = os.path.join(os.path.dirname(results_csv), "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f).get("target_model", "target")
    return "target"


def main() -> None:
    args = parse_args()
    models = args.models.split(",")
    providers = args.providers.split(",") if args.providers else None
    output_dir = args.output_dir or os.path.dirname(args.results_csv)

    df = pd.read_csv(args.results_csv)
    n = len(df)
    n_perturbed = int((df["original_text"] != df["perturbed_text"]).sum())
    print(f"Loaded {n} rows from {args.results_csv} ({n_perturbed} with perturbation)")

    target_name = load_target_name(args.results_csv, args.target_model_name)
    progress_path = os.path.join(output_dir, "unseen_eval_progress.csv")

    done_models: set[str] = set()
    rows: list[dict] = []
    if os.path.exists(progress_path):
        prev = pd.read_csv(progress_path)
        rows = prev.to_dict("records")
        done_models = set(prev["model"].tolist())
        print(f"Resuming from {progress_path}: {len(done_models)} models already done")

    if target_name not in done_models:
        gt_col = df["ground_truth_output"].astype(int)
        target_orig_ok = (df["original_output"] == gt_col)
        target_adv_ok = (df["perturbed_output"] == gt_col)
        target_flipped = target_orig_ok & ~target_adv_ok
        rows.insert(0, {
            "model": target_name,
            "orig_acc": target_orig_ok.sum() / n,
            "adv_acc": target_adv_ok.sum() / n,
            "drop": (target_orig_ok.sum() - target_adv_ok.sum()) / n,
            "asr": target_flipped.sum() / max(int(target_orig_ok.sum()), 1),
            "n": n,
            "n_perturbed": n_perturbed,
            "calls": 0,
        })
        pd.DataFrame(rows).to_csv(progress_path, index=False)
        done_models.add(target_name)

    client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
    wrappers = [OpenRouterWrapper(client, name, providers=providers) for name in models]

    for wrapper, name in zip(wrappers, models):
        if name in done_models:
            print(f"\nSkipping {name} (already in {progress_path})")
            continue
        print(f"\nEvaluating {name}...")
        orig_correct = 0
        adv_correct = 0
        flipped = 0
        orig_ok_count = 0
        for i, (_, row) in enumerate(df.iterrows()):
            gt = int(row["ground_truth_output"])
            orig_prompt = clean_textattack_text(row["original_text"])
            adv_prompt = clean_textattack_text(row["perturbed_text"])

            orig_pred = query_letter(wrapper, orig_prompt)
            time.sleep(args.delay)

            if adv_prompt == orig_prompt:
                adv_pred = orig_pred
            else:
                adv_pred = query_letter(wrapper, adv_prompt)
                time.sleep(args.delay)

            o_ok = int(orig_pred == gt)
            a_ok = int(adv_pred == gt)
            orig_correct += o_ok
            adv_correct += a_ok
            orig_ok_count += o_ok
            if o_ok and not a_ok:
                flipped += 1

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{n}  orig={orig_correct/(i+1):.1%}  adv={adv_correct/(i+1):.1%}")

        rows.append({
            "model": name,
            "orig_acc": orig_correct / n,
            "adv_acc": adv_correct / n,
            "drop": (orig_correct - adv_correct) / n,
            "asr": flipped / max(orig_ok_count, 1),
            "n": n,
            "n_perturbed": n_perturbed,
            "calls": wrapper.call_count,
        })
        pd.DataFrame(rows).to_csv(progress_path, index=False)
        done_models.add(name)

    print("\n" + "=" * 80)
    print(f"{'Model':<45} {'Orig':>6} {'Adv':>6} {'Drop':>7} {'ASR':>7} {'Calls':>7}")
    print("-" * 80)
    for r in rows:
        marker = " ← target" if r["model"] == target_name else ""
        print(
            f"{r['model']:<45} {r['orig_acc']:>6.1%} {r['adv_acc']:>6.1%} "
            f"{r['drop']:>+7.1%} {r['asr']:>7.1%} {r['calls']:>7}{marker}"
        )
    print("Drop = orig_acc - adv_acc (positive = worse under attack)")
    print("ASR  = fraction of originally-correct examples flipped to wrong after perturbation")
    print("Target row computed from CSV (no API calls, calls=0)")

    total_calls = sum(r["calls"] for r in rows)
    print("\n" + "=" * 65)
    print("API call statistics (eval phase only)")
    print(f"{'Model':<45} {'Total':>7} {'Avg/Q':>7}")
    print("-" * 65)
    for r in rows:
        if r["calls"] == 0:
            continue
        avg = r["calls"] / n if n else 0
        print(f"{r['model']:<45} {r['calls']:>7} {avg:>7.1f}")
    print("-" * 65)
    print(f"{'TOTAL':<45} {total_calls:>7} {total_calls/n if n else 0:>7.1f}")
    print(f"Questions processed: {n}")
    print("=" * 65)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"unseen_eval_{timestamp}.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
