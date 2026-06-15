from pathlib import Path

from trl import DPOConfig, DPOTrainer


def format_for_dpo(example):
    prompt = example["question"]
    chosen = example["chosen"]
    rejected = example["rejected"]
    return {
        "chosen": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": chosen},
        ],
        "rejected": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rejected},
        ],
    }


def train_dpo_base(
    model,
    tokenizer,
    train_ds,
    batch_size: int,
    cache_path: Path,
):
    training_args = DPOConfig(
        output_dir=str((cache_path / "dpo_output").resolve()),
        per_device_train_batch_size=batch_size,
        report_to=[],
        logging_strategy="steps",
        logging_steps=1,
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        learning_rate=5e-5,
        num_train_epochs=3,
        gradient_accumulation_steps=4,
    )
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=train_ds["train"],
        eval_dataset=train_ds["test"],
    )
    trainer.train()
    return model
