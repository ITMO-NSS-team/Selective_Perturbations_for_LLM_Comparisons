import logging
import os
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    logger: logging.Logger, log_level: str, log_file: Optional[str] = None
) -> None:
    """
    Configure logging for the entire application.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, logs only to console.
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    # Create formatter with module name
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_path}")


def setup_environment(
    gpu: str,
    disable_wandb: bool,
    disable_tokenizers_parallelism: bool,
    logger: logging.Logger | None = None,
) -> None:
    """Configure environment variables."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    if logger is not None:
        logger.info(f"Using GPU: {gpu}")

    if disable_tokenizers_parallelism:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if logger is not None:
            logger.debug("Tokenizers parallelism disabled")

    if disable_wandb:
        os.environ["WANDB_DISABLED"] = "true"
        if logger is not None:
            logger.debug("Weights & Biases disabled")
