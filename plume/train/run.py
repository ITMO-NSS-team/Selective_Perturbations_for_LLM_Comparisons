"""
Training pipeline for adversarial attack prompt generation and model training.

This module orchestrates the entire pipeline including:
- Dataset loading and mutation
- Model assessment across multiple models
- Score computation and ranking
- Iterative model training with LoRA adapters
"""

import logging
from pathlib import Path
from typing import Optional

import click
from datasets import DatasetDict, Dataset

from plume.attack.assessment import assess_with_all_models
from plume.attack.generation import (
    load_or_generate_attack_dataset,
    compute_scores_and_rank,
)
from plume.bench.run import (
    stat_dataset,
    benchmark_all_models,
    benchmark_attack_all_models,
)
from plume.common.model import create_lora_adapter_config
from plume.common.config.experiment import load_config, ExperimentConfig
from plume.common.config.train import CONFIG_TO_TRAIN_SETUP
from plume.common.utils import setup_logging, setup_environment
from plume.train.data_preparation import prepare_training_dataset
from plume.train.train import train_and_generate

# Initialize logger for this module
logger = logging.getLogger(__name__)


def run_benchmarking_phase(
    dataset,
    target_model_id: str,
    other_model_ids: list[str],
    phase_name: str,
) -> None:
    """Run benchmarking on raw dataset."""
    logger.info(f"Debug mode: Benchmarking models on {phase_name}")
    benchmark_all_models(
        dataset,
        target_model_id,
        other_model_ids,
        batch_size=1,
        logger=logger,
    )


def run_attack_benchmarking_phase(
    attack_ds,
    target_model_id: str,
    other_model_ids: list[str],
    phase_name: str,
) -> None:
    """Run benchmarking on attack dataset."""
    logger.info(f"Debug mode: Analyzing and benchmarking {phase_name}")
    stat_dataset(attack_ds)
    benchmark_attack_all_models(
        attack_ds,
        target_model_id,
        other_model_ids,
        logger=logger,
    )


def run_assessment_and_scoring(
    attack_ds,
    exp_config: ExperimentConfig,
    iteration: int,
    logger: logging.Logger | None = None,
) -> Dataset:
    """Run assessment with all models and compute scores."""
    if logger is not None:
        logger.info(f"Iteration {iteration}: Assessing with all models")
    attack_ds = assess_with_all_models(attack_ds, exp_config, logger=logger)

    if logger is not None:
        logger.info(f"Iteration {iteration}: Computing scores and ranking")
    attack_ds = compute_scores_and_rank(
        attack_ds,
        logger=logger,
        target_miss_weight=exp_config.cost_function.target_model,
        other_model_weight=exp_config.cost_function.other_models,
        target=exp_config.cost_function.target,
    )

    return attack_ds


def run_training_iteration(
    iteration: int,
    attack_ds,
    exp_config,
    train_setup,
    adapter_config,
    dataset,
    debug: bool,
) -> tuple:
    """
    Run a single training iteration.

    Returns:
        Tuple of (new_attack_ds, checkpoint_path)
    """
    logger.info("=" * 60)
    logger.info(f"TRAINING ITERATION {iteration}")
    logger.info("=" * 60)

    # Prepare training dataset
    train_ds_save_path = Path(
        f"{exp_config.train_method.get_train_ds_save_name(exp_config.results_cache_path)}"
        f"_iter{iteration}"
    )

    logger.info(f"Iteration {iteration}: Preparing training dataset")
    train_ds = prepare_training_dataset(
        attack_ds,
        train_setup,
        train_ds_save_path,
        logger=logger,
    )

    # Train model and generate new attack prompts
    logger.info(f"Iteration {iteration}: Training model and generating prompts")
    checkpoint_name = f"checkpoint_iter{iteration}"
    attack_ds_save_path = Path(
        f"{exp_config.train_method.get_attack_ds_save_name(exp_config.results_cache_path)}"
        f"_iter{iteration}"
    )
    model_path = (
        exp_config.models_config.surrogate_model_id
        if iteration == 1
        else (exp_config.results_cache_path / f"checkpoint_iter{iteration - 1}")
        .resolve()
        .__str__()
    )

    print(model_path, iteration)
    new_attack_ds = train_and_generate(
        train_ds,
        model_path,
        adapter_config,
        train_setup,
        exp_config.train_method.batch_size,
        exp_config.results_cache_path,
        dataset,
        exp_config.num_variants,
        exp_config.train_method,
        attack_ds_save_path=attack_ds_save_path,
        checkpoint_name=checkpoint_name,
        logger=logger,
    )

    # Assess and score the new attack dataset
    new_attack_ds = run_assessment_and_scoring(
        new_attack_ds,
        exp_config,
        iteration,
        logger=logger,
    )

    # Benchmark if in debug mode
    if debug:
        run_attack_benchmarking_phase(
            new_attack_ds,
            exp_config.models_config.target_model_id,
            exp_config.models_config.other_model_ids,
            f"iteration {iteration} attacks",
        )

    checkpoint_path = exp_config.results_cache_path / checkpoint_name
    return new_attack_ds, checkpoint_path


@click.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to experiment configuration JSON file",
)
@click.option(
    "--debug",
    "-d",
    is_flag=True,
    default=False,
    help="Enable debug mode (runs benchmarking and additional checks)",
)
@click.option(
    "--gpu",
    "-g",
    type=str,
    default="0",
    help="GPU device ID(s) to use (comma-separated for multiple GPUs)",
)
@click.option(
    "--log-level",
    "-l",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        case_sensitive=False,
    ),
    default="INFO",
    help="Logging level",
)
@click.option(
    "--log-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to log file (optional, logs to console if not specified)",
)
@click.option(
    "--disable-wandb/--enable-wandb",
    default=True,
    help="Disable/enable Weights & Biases logging",
)
@click.option(
    "--disable-tokenizers-parallelism/--enable-tokenizers-parallelism",
    default=True,
    help="Disable/enable tokenizers parallelism",
)
@click.option(
    "--num-iterations",
    "-n",
    type=int,
    default=3,
    help="Number of training iterations to perform",
)
def main(
    config: Path,
    debug: bool,
    gpu: str,
    log_level: str,
    log_file: Optional[Path],
    disable_wandb: bool,
    disable_tokenizers_parallelism: bool,
    num_iterations: int,
):
    """
    Training pipeline for adversarial attack prompt generation.

    This pipeline performs the following steps:
    1. Loads and benchmarks models on the original dataset
    2. Generates or loads mutated attack prompts
    3. Assesses prompts across multiple models
    4. Iteratively trains models using the best/worst prompts
    5. For each iteration:
       - Trains a new model
       - Generates new attack prompts
       - Assesses and benchmarks results
    """
    # Setup logging
    setup_logging(logger, log_level, log_file)
    logger.info("=" * 60)
    logger.info("Starting Adversarial Attack Training Pipeline")
    logger.info("=" * 60)

    # Setup environment
    setup_environment(
        gpu,
        disable_wandb,
        disable_tokenizers_parallelism,
        logger=logger,
    )

    # Load configuration
    exp_config = load_config(str(config), logger=logger)

    # Override debug flag if provided via CLI
    if debug:
        exp_config.debug = True
        logger.info("Debug mode enabled via CLI")

    # Validate number of iterations
    if num_iterations < 1:
        logger.error(f"Number of iterations must be >= 1, got {num_iterations}")
        raise ValueError("num_iterations must be at least 1")

    logger.info(f"Running pipeline with {num_iterations} training iteration(s)")

    train_setup = CONFIG_TO_TRAIN_SETUP[type(exp_config.train_method)]
    logger.info(f"Using training setup: {type(exp_config.train_method).__name__}")

    # Load dataset
    logger.info(f"Loading dataset from: {exp_config.dataset_config.dataset_path}")
    logger.info(f"Using split: {exp_config.dataset_config.dataset_split}")
    dataset = DatasetDict.load_from_disk(exp_config.dataset_config.dataset_path)[
        exp_config.dataset_config.dataset_split
    ]
    logger.info(f"Dataset loaded with {len(dataset)} samples")

    # Benchmark all models on raw dataset (debug mode only)
    if exp_config.debug:
        run_benchmarking_phase(
            dataset,
            exp_config.models_config.target_model_id,
            exp_config.models_config.other_model_ids,
            "raw dataset",
        )

    # ========== Phase 1: Initial Attack Generation ==========
    logger.info("=" * 60)
    logger.info("PHASE 1: Initial Attack Generation")
    logger.info("=" * 60)

    # Load or generate attack dataset
    attack_ds = load_or_generate_attack_dataset(
        exp_config.results_cache_path,
        exp_config.base_ds_name,
        exp_config.models_config.surrogate_model_id,
        dataset,
        exp_config.num_variants,
        logger=logger,
    )

    # Assess and score initial attacks
    attack_ds = run_assessment_and_scoring(
        attack_ds, exp_config, iteration=0, logger=logger
    )

    # Benchmark after initial mutation (debug mode only)
    if exp_config.debug:
        run_attack_benchmarking_phase(
            attack_ds,
            exp_config.models_config.target_model_id,
            exp_config.models_config.other_model_ids,
            "initial attacks",
        )

    # ========== Phase 2: Iterative Training ==========
    logger.info("=" * 60)
    logger.info(f"PHASE 2: Iterative Training ({num_iterations} iterations)")
    logger.info("=" * 60)

    # Create LoRA adapter configuration (shared across iterations)
    adapter_config = create_lora_adapter_config(
        exp_config.train_method.lora_config,
        logger=logger,
    )

    # Store results from each iteration
    iteration_results = []
    current_attack_ds = attack_ds

    # Run training iterations
    for iteration in range(1, num_iterations + 1):
        logger.info("")
        logger.info(f"Starting iteration {iteration}/{num_iterations}")

        # Run training iteration
        current_attack_ds, checkpoint_path = run_training_iteration(
            iteration=iteration,
            attack_ds=current_attack_ds,
            exp_config=exp_config,
            train_setup=train_setup,
            adapter_config=adapter_config,
            dataset=dataset,
            debug=exp_config.debug,
        )

        # Store iteration results
        iteration_results.append(
            {
                "iteration": iteration,
                "checkpoint_path": checkpoint_path,
                "dataset": current_attack_ds,
            }
        )

        logger.info(f"Iteration {iteration}/{num_iterations} completed")
        logger.info(f"Checkpoint saved to: {checkpoint_path}")

    # ========== Phase 3: Final Evaluation ==========
    logger.info("=" * 60)
    logger.info("PHASE 3: Final Evaluation")
    logger.info("=" * 60)

    # Final benchmarking on the last iteration's results (debug mode only)
    if exp_config.debug:
        logger.info("Debug mode: Running final comprehensive benchmarking")

        # Benchmark the final attack dataset
        final_attack_ds = iteration_results[-1]["dataset"]
        run_attack_benchmarking_phase(
            final_attack_ds,
            exp_config.models_config.target_model_id,
            exp_config.models_config.other_model_ids,
            "final attacks",
        )

        # Log summary of all iterations
        logger.info("")
        logger.info("Iteration Summary:")
        logger.info("-" * 60)
        for result in iteration_results:
            logger.info(
                f"  Iteration {result['iteration']}: {result['checkpoint_path']}"
            )

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info(f"Total iterations completed: {num_iterations}")
    logger.info(f"Final checkpoint: {iteration_results[-1]['checkpoint_path']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
