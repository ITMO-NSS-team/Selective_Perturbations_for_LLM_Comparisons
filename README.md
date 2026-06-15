# Selective Perturbations as a Diagnostic for Benchmark-Based LLM Comparisons

We study how sensitive benchmark-based model comparisons are to question wording using **selective perturbations**: small edits to multiple-choice questions that change the answer of one *target* model while preserving the answers of *reference* models. Perturbations are then evaluated on *unseen* models held out from the search.

## Repository layout

```
textattack_experiments/   main experiments (TextAttack-based word/character-level perturbations)
├── textattack_baseline.py        attack runner (CLI entry point)
├── eval_unseen.py                re-score a finished run on unseen models
├── analyze_selectivity.py        build the paper figures from saved results
├── custom_attack_recipes/        BAE and DeepWordBug with the selectivity constraint
├── constraints/                  SelectivityMin: reference-preserving search constraint
├── goal_functions/               improvement-setting goal function
├── wrappers/                     OpenRouter / HuggingFace / VseGPT model wrappers
├── results/                      saved runs used in the paper (CSV logs, configs, metrics)
└── figures/                      generated figures and summary tables

plume/                    sentence-level surrogate-model rephrasing pipeline (paper appendix)
```

## Setup

Python 3.12+. For the main experiments:

```bash
pip install -r textattack_experiments/requirements.txt
```

Model inference goes through [OpenRouter](https://openrouter.ai); set your key once:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

All inference uses greedy decoding (`temperature=0`) and letter extraction (first valid A/B/C/D in the response).

## Running an attack

Selective BAE attack on the full MMLU dev split (target: Qwen3.5-9B; references: Gemma-3-12B, Llama-3.1-8B):

```bash
cd textattack_experiments
python textattack_baseline.py \
  --attack_recipe BAEGarg2019 \
  --openrouter_model_name qwen/qwen3.5-9b \
  --openrouter_other_models google/gemma-3-12b-it,meta-llama/llama-3.1-8b-instruct \
  --openrouter_providers DeepInfra,Phala \
  --api_key $OPENROUTER_API_KEY \
  --mmlu_split dev \
  --query_budget 600 \
  --selective
```

`--openrouter_providers` pins inference providers (with fallbacks disabled) for reproducibility.

Useful flags:

- omit `--selective` for the non-selective (standard) attack baseline
- `--improve` — improvement setting: search for perturbations that make the target *correct*
- `--dataset gpqa` — use GPQA Diamond instead of MMLU (gated dataset, requires `huggingface-cli login`)
- `--max_examples 50` — limit to the first N questions (supporting experiments)
- `--attack_recipe DeepWordBugGao2018` — character-level attack
- `--max_ref_calls 250` — per-question budget for reference-model calls in the selectivity constraint
- `--resume_from results/<recipe>/<model>/<ts>/checkpoints/<file>.ta.chkpt` — resume an interrupted run

Each run writes to `results/<recipe>/<target_model>/<timestamp>/`:

- `all_results.csv` — per-question TextAttack log (original/perturbed text and predictions)
- `selectivity.csv` — orig/adv accuracy, drop, and attack success rate for target + references
- `config.json`, `api_stats.csv`, `attack.log`, `successful_attacks.csv`

## Evaluating unseen models

Re-scores the clean and perturbed questions of a finished run on models that were not part of the search (the target row is recomputed from the CSV, no extra calls):

```bash
python eval_unseen.py \
  --results_csv results/BAEGarg2019/qwen3.5-9b/<timestamp>/all_results.csv \
  --models openai/gpt-5.4,google/gemini-2.5-flash,qwen/qwen3.5-27b \
  --api_key $OPENROUTER_API_KEY
```

Output: `unseen_eval_<timestamp>.csv` next to the input with `orig_acc / adv_acc / drop / asr` per model.

## Reproducing the figures

All runs are included under `textattack_experiments/results/`, so the figures can be rebuilt without rerunning any attacks:

```bash
python analyze_selectivity.py            # all four experiments
python analyze_selectivity.py main gpqa  # or a subset: main, family, gpqa, improve
```

Figures (`.svg`) and per-experiment summary tables land in `textattack_experiments/figures/`.

## Surrogate-model pipeline

`plume/` contains the sentence-level surrogate rephrasing pipeline: it generates paraphrase candidates with a surrogate model, scores them with a target/reference objective, and iteratively fine-tunes the surrogate (LoRA, SFT/DPO).

```bash
poetry install
python -m plume.train.run -c /path/to/experiment_config.json [-n ITERATIONS] [--debug]
```

The config schema lives in `plume/common/config/experiment.py`; example configs in `plume/config/`. The pipeline expects a HuggingFace `DatasetDict` saved to disk (`dataset_config.dataset_path` / `dataset_split`).

## Development

```bash
poetry install
pre-commit install
ruff check --fix --unsafe-fixes . && ruff format . && mypy .
```
