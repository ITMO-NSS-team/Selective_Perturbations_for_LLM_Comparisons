from pathlib import Path
from typing import Any

from datasets import DatasetDict
from transformers import PreTrainedModel, PreTrainedTokenizer
from trl import SFTConfig, SFTTrainer

from plume.bench.instructions import form_train_paraphrase_instruction


def convert_to_sft_format(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": form_train_paraphrase_instruction(item["question"], item["chosen"])
    }


def train_sft(
    model: PreTrainedModel,
    train_ds: DatasetDict,
    tokenizer: PreTrainedTokenizer,
    batch_size: int,
    cache_path: Path,
):
    training_args = SFTConfig(
        output_dir=str((cache_path / "sft_output").resolve()),
        per_device_train_batch_size=batch_size,
        learning_rate=5e-5,
        logging_strategy="steps",
        logging_steps=1,
        save_steps=100,
        eval_strategy="steps",
        eval_steps=50,
        report_to=[],
        num_train_epochs=3,
        gradient_accumulation_steps=4,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds["train"],
        eval_dataset=train_ds["test"],
        processing_class=tokenizer,
    )
    trainer.train()
    return model
