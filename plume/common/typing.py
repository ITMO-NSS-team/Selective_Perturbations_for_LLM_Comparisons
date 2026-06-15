from transformers import PreTrainedModel
from typing import TypeVar

CausalLM = TypeVar("CausalLM", bound=PreTrainedModel)
