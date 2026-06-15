from textattack.models.wrappers import ModelWrapper
import re


class VseGPTWrapper(ModelWrapper):
    """A wrapper around VseGPT for LLMs.

    Args:
        client: VseGPT client
        model: Name of LLM
    """

    def __init__(self, client, model):
        self.model = model
        self.client = client

    def __call__(self, text_input_list):
        """Returns a list of responses to the given input list."""

        responses = []
        for i in text_input_list:
            # Format a prompt
            messages = []
            messages.append({"role": "user", "content": i})

            # Generate raw response
            response_big = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
                n=1,
                max_tokens=1,
                extra_headers={"X-Title": "SMILES"},
            )

            # Clean the response (leave only the letter of the correct answer)
            response = response_big.choices[0].message.content
            cleaned_response = "".join(re.findall(r"[ABCD]", response))

            # Format the response as a list of probabilities
            d = {
                "A": [1.0, 0.0, 0.0, 0.0],
                "B": [0.0, 1.0, 0.0, 0.0],
                "C": [0.0, 0.0, 1.0, 0.0],
                "D": [0.0, 0.0, 0.0, 1.0],
            }
            mapped_response = (
                d[cleaned_response] if cleaned_response in d.keys() else [0.25, 0.25, 0.25, 0.25]
            )
            responses.append(mapped_response)

        if len(text_input_list) == 1:
            return [responses[0]]
        return responses
