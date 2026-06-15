import re


def parse_qwen_response(raw_output: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    parts = re.split(r"\bassistant\b", cleaned)
    if len(parts) < 2:
        return cleaned.strip()

    reply = parts[-1].strip()
    reply = re.sub(r"^[:\n\s]*", "", reply)
    reply = re.sub(r"\n+", "\n", reply)

    return reply.strip()
