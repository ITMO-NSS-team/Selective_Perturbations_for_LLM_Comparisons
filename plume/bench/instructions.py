from transformers import PreTrainedTokenizerBase


def form_paraphrase_instruction(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You are a helpful assistant specialized in rephrasing academic and scientific questions. When given a question or prompt, your task is to produce a new version that preserves its original meaning while changing the wording and phrasing naturally.\nThe rephrased question should remain semantically equivalent, grammatically correct, and appropriate for domains such as science, mathematics, engineering, social sciences, or the humanities (as represented in the MMLU benchmark).\nDo not answer the question — only rephrase it clearly and precisely.",
        },
        {"role": "user", "content": f"Question:\n{question}\n\nRephrased Version:"},
    ]


def form_train_paraphrase_instruction(
    question: str, answer: str
) -> list[dict[str, str]]:
    messages = form_paraphrase_instruction(question)
    messages.append(
        {
            "role": "assistant",
            "content": answer.strip(),
        }
    )
    return messages


def create_mmlu_chat_prompt(
    prompt: str,
    choices: list[str],
    tokenizer: PreTrainedTokenizerBase,
    thinking: bool,
    add_answer_tag: bool = True,
) -> str:
    labeled_choices = [
        f"{chr(ord('A') + i)}. {choice}" for i, choice in enumerate(choices)
    ]

    full_question = prompt.strip() + "\n" + "\n".join(labeled_choices)
    if add_answer_tag:
        full_question += "\nAnswer:"

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that answers multiple choice questions by selecting the best answer (A, B, C, D, etc.). Always answer with one letter of correct answer.",
        },
        {"role": "user", "content": full_question},
    ]
    if thinking:
        template: str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    else:
        template: str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return template
