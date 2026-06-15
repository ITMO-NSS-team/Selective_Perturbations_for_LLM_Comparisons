"""Selectivity analysis: target vs reference accuracy drop.

Reads `selectivity.csv` from the run folders of each experiment
(3 target models x {selective, non-selective}) and produces the paper figures:
how much more the target's accuracy drops compared to the average reference.

Run from the `textattack_experiments` directory (or anywhere — paths are
resolved relative to this file):

    python analyze_selectivity.py                 # all experiments
    python analyze_selectivity.py main gpqa       # a subset

Figures (.svg) and per-experiment summary tables (.csv) go to `figures/`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "BAEGarg2019"

# Each experiment: list of (target_label, run_folder, mode).
# `negate_drop=True` for the improvement setting, where the attack is asked to
# *raise* target accuracy, so the quantity of interest is -drop (the rise).
EXPERIMENTS = {
    # Full MMLU dev split (285 questions), cross-family targets (Fig. 2, Table 1)
    "main": {
        "plot": "main_plot",
        "negate_drop": False,
        "runs": [
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260501_100901", "non-selective"),
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260501_100817", "selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260502_134819", "non-selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260502_134702", "selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260502_134946", "non-selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260502_134919", "selective"),
        ],
    },
    # Gemma-3 intra-family targets, 50 MMLU questions (Fig. 2, Table 9)
    "family": {
        "plot": "family_plot",
        "negate_drop": False,
        "runs": [
            ("gemma-3-4b-it", RESULTS / "gemma-3-4b-it" / "20260420_055408", "non-selective"),
            ("gemma-3-4b-it", RESULTS / "gemma-3-4b-it" / "20260420_102947", "selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260420_050342", "non-selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260420_050330", "selective"),
            ("gemma-3-27b-it", RESULTS / "gemma-3-27b-it" / "20260420_053317", "non-selective"),
            ("gemma-3-27b-it", RESULTS / "gemma-3-27b-it" / "20260420_053219", "selective"),
        ],
    },
    # GPQA Diamond, first 50 questions (Fig. 2, Table 2)
    "gpqa": {
        "plot": "gpqa_plot",
        "negate_drop": False,
        "runs": [
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260501_105934", "non-selective"),
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260501_105452", "selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260502_235634", "non-selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260502_140317", "selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260503_021839", "non-selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260503_021707", "selective"),
        ],
    },
    # Improvement setting: attack raises target accuracy, 50 MMLU questions (Table 11)
    "improve": {
        "plot": "rise_plot",
        "negate_drop": True,
        "runs": [
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260421_115231", "non-selective"),
            ("qwen3.5-9b", RESULTS / "qwen3.5-9b" / "20260421_115130", "selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260421_115555", "non-selective"),
            ("gemma-3-12b-it", RESULTS / "gemma-3-12b-it" / "20260421_115506", "selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260421_160223", "non-selective"),
            ("llama-3.1-8b", RESULTS / "llama-3.1-8b-instruct" / "20260421_131311", "selective"),
        ],
    },
}


def summarize(folder: Path, negate_drop: bool) -> dict:
    """Read selectivity.csv. First row = target, remaining rows = refs."""
    df = pd.read_csv(folder / "selectivity.csv")
    sign = -1.0 if negate_drop else 1.0
    target_row = df.iloc[0]
    ref_rows = df.iloc[1:]
    return {
        "target_model": target_row["model"],
        "target_orig_acc": target_row["orig_acc"],
        "target_adv_acc": target_row["adv_acc"],
        "target_drop": sign * target_row["drop"],
        "avg_ref_orig_acc": ref_rows["orig_acc"].mean(),
        "avg_ref_adv_acc": ref_rows["adv_acc"].mean(),
        "avg_ref_drop": sign * ref_rows["drop"].mean(),
        "n_refs": len(ref_rows),
        "ref_models": list(ref_rows["model"]),
        "n": int(target_row["n"]),
    }


def collect(experiment: dict) -> pd.DataFrame:
    rows = []
    for label, folder, mode in experiment["runs"]:
        s = summarize(folder, experiment["negate_drop"])
        s["target_label"] = label
        s["mode"] = mode
        # how much more the target drops (or rises) compared to refs
        s["delta"] = s["target_drop"] - s["avg_ref_drop"]
        rows.append(s)
    return pd.DataFrame(rows)


def plot(per_run: pd.DataFrame, out_path: Path, ylabel: str) -> None:
    """Grouped bars per target: light bar = target drop, dark overlay = avg ref
    drop. The light portion sticking out above the dark bar is the delta."""
    matplotlib.rcParams.update({"font.size": 33})
    models = list(per_run["target_label"].drop_duplicates())
    modes = ["non-selective", "selective"]
    mode_colors = {"non-selective": "#89AFC2", "selective": "#F2CB8C"}

    x = np.arange(len(models))
    width = 0.32
    inner_gap = 0.10

    fig, ax = plt.subplots(figsize=(15, 15))
    for i, mode in enumerate(modes):
        subset = per_run[per_run["mode"] == mode].set_index("target_label").reindex(models)
        sign = -1 if i == 0 else 1
        offset = sign * (width / 2 + inner_gap / 2)
        color = mode_colors[mode]
        # clip negative values to 0 (only show the direction of interest)
        target_drop_clip = subset["target_drop"].clip(lower=0)
        ref_drop_clip = subset["avg_ref_drop"].clip(lower=0)
        ax.bar(x + offset, target_drop_clip, width, color=color, alpha=0.50,
               edgecolor=color, linewidth=1.2, label=f"{mode} · target_drop")
        ax.bar(x + offset, ref_drop_clip, width, color=color, alpha=1.0,
               label=f"{mode} · avg_ref_drop")
        for xi, td, rd in zip(x + offset, target_drop_clip, ref_drop_clip):
            if pd.notna(td) and pd.notna(rd):
                ax.text(xi, td, f"Δ{td - rd:.2f}", ha="center", va="bottom", fontsize=33)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=25, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", metavar="EXPERIMENT",
                        help=f"Which experiments to analyze: {', '.join(EXPERIMENTS)} (default: all)")
    parser.add_argument("--out-dir", type=Path, default=HERE / "figures",
                        help="Output directory for figures and summary tables")
    args = parser.parse_args()

    names = args.experiments or list(EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(sorted(unknown))} "
                     f"(choose from {', '.join(EXPERIMENTS)})")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["target_label", "mode", "target_orig_acc", "target_adv_acc",
            "target_drop", "avg_ref_drop", "delta", "n", "n_refs"]
    for name in names:
        exp = EXPERIMENTS[name]
        per_run = collect(exp)
        ylabel = ("rise (adv_acc − orig_acc), clipped to ≥ 0" if exp["negate_drop"]
                  else "drop (orig_acc − adv_acc), clipped to ≥ 0")
        plot(per_run, args.out_dir / f"{exp['plot']}.svg", ylabel)
        per_run[cols].to_csv(args.out_dir / f"{name}_summary.csv", index=False)
        print(f"=== {name} -> {exp['plot']}.svg")
        print(per_run[cols].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
