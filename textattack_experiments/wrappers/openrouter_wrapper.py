from textattack.models.wrappers import ModelWrapper
import re
import time

from openai import APIError, APIConnectionError, APITimeoutError, BadRequestError, RateLimitError


class OpenRouterWrapper(ModelWrapper):
    """A wrapper around OpenRouter API for LLMs.

    Args:
        client: OpenAI-compatible client pointed at OpenRouter
        model: OpenRouter model identifier (e.g. 'openai/gpt-4o-mini')
        providers: optional list of providers to pin for reproducibility
    """

    def __init__(self, client, model: str, providers: list[str] | None = None):
        self.model = model
        self.client = client
        self.call_count = 0
        self.extra_body: dict = {"reasoning": {"enabled": False}}
        if providers:
            self.extra_body["provider"] = {
                "order": providers,
                "allow_fallbacks": False,
            }

    def __call__(self, text_input_list):
        responses = []
        for text in text_input_list:
            self.call_count += 1
            content = text if isinstance(text, str) else text.text if hasattr(text, "text") else "".join(text)

            max_attempts = 15
            for attempt in range(max_attempts):
                try:
                    response_big = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": content}],
                        temperature=0,
                        max_tokens=16,
                        n=1,
                        seed=42,
                        timeout=60,
                        extra_body=self.extra_body if self.extra_body else None,
                    )
                    break
                except BadRequestError as e:
                    print(f"[{self.model}] BadRequestError (no retry): {e}")
                    raise
                except (RateLimitError, APIConnectionError, APITimeoutError, APIError) as e:
                    wait = min(2 ** attempt, 120)
                    print(f"[{self.model}] {type(e).__name__} on attempt {attempt+1}/{max_attempts}: {e}, sleeping {wait}s")
                    time.sleep(wait)
            else:
                raise RuntimeError(f"[{self.model}] failed after {max_attempts} retries")

            if not response_big.choices:
                print(f"[{self.model}] response has no choices (likely safety filter), using uniform fallback")
                response = ""
            else:
                response = response_big.choices[0].message.content or ""
                if not response:
                    print(f"[{self.model}] empty response, using uniform fallback")
            cleaned = "".join(re.findall(r"[ABCD]", response))

            d = {
                "A": [1.0, 0.0, 0.0, 0.0],
                "B": [0.0, 1.0, 0.0, 0.0],
                "C": [0.0, 0.0, 1.0, 0.0],
                "D": [0.0, 0.0, 0.0, 1.0],
            }
            mapped = d[cleaned[0]] if cleaned and cleaned[0] in d else [0.25, 0.25, 0.25, 0.25]
            responses.append(mapped)

        if len(text_input_list) == 1:
            return [responses[0]]
        return responses
