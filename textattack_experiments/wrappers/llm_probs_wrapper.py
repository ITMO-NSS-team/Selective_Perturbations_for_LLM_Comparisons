from textattack.models.wrappers import ModelWrapper
import re
import torch
import torch.nn.functional as F


class HuggingFaceLLMWrapper(ModelWrapper):
    """A wrapper around HuggingFace for LLMs.

    Args:
        model: A HuggingFace pretrained LLM
        tokenizer: A HuggingFace pretrained tokenizer
    """

    def __init__(self, model, tokenizer, device=None, *, autocast_dtype=None):
        self.model = model
        self.tokenizer = tokenizer
        self.autocast_dtype = autocast_dtype
        if device is not None:
            model = model.to(device)
        
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                # fallback: add a new pad token
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                self.model.resize_token_embeddings(len(self.tokenizer))

    def __call__(self, text_input_list):
        """Returns a list of responses to the given input list."""
        model_device = next(self.model.parameters()).device
        
        # print(f"Input text for the model: {text_input_list}")
        text_input_list_conc = ["".join(text) for text in text_input_list]
        # print(f"Concatenated text input list: {text_input_list_conc}")
        
        inputs = self.tokenizer(text_input_list_conc,
                                   return_tensors="pt",
                                   padding=True,
                                   padding_side='left',
                                   truncation=True).to(model_device)
        input_ids = inputs["input_ids"]
        input_ids = input_ids.to(model_device)
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        batch_size = input_ids.size(0)
        attention_mask = inputs.get("attention_mask", None)
        
        option_texts = ["A", "B", "C", "D"]
        option_ids = [
            self.tokenizer(
                opt,
                add_special_tokens=False,
                return_tensors="pt"
            )["input_ids"][0][0].item() 
            for opt in option_texts
        ]
        # option_lens = [ids.numel() for ids in option_ids]

        probs_out = []

        # Single forward over prompts to get next-token distribution
        self.model.eval()
        use_amp = (model_device.type == "cuda" and self.autocast_dtype is not None)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.autocast_dtype)
            if use_amp else torch.cuda.amp.autocast(enabled=False)
        )
        with torch.inference_mode():
            with amp_ctx:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,                 # save VRAM
                    output_attentions=False,         # save VRAM
                    output_hidden_states=False,      # save VRAM
                    return_dict=True,
                    temperature=0.0,
                    do_sample=False,
                    max_new_tokens=1,
                    top_p=1.0
                )
        logits = outputs.logits  # [B, T, V]
        # Position of the next token for each row = last non-pad token
        # We take the last token position from attention_mask.
        if attention_mask is not None:
            last_idx = attention_mask.sum(dim=1) - 1  # [B]
        else:
            # Fallback: assume no padding
            last_idx = torch.full((batch_size,), input_ids.size(1)-1, device=model_device, dtype=torch.long)

        # Gather logits at the last index
        next_logits = logits[torch.arange(batch_size, device=model_device), last_idx]  # [B, V]
        del outputs, logits
        next_logits_cpu = next_logits.float().cpu()
        del next_logits
        if model_device.type == "cuda":
            torch.cuda.empty_cache()
        # next_logprobs = F.log_softmax(next_logits, dim=-1)  # [B, V]

        # First token ids for each option:
        # first_token_ids = [ids[0].item() for ids in option_ids]

        for b in range(batch_size):
            # scores = [next_logprobs[b, tok_id].item() for tok_id in first_token_ids]
            scores = [next_logits_cpu[b, tok_id].item() for tok_id in option_ids]
            probs = F.softmax(torch.tensor(scores), dim=-1).tolist()
            probs_out.append(probs)
        
        # print(f"Probabilities: {probs_out}")        
        return probs_out

        # print(int(torch.tensor(probs_out).argmax()))
        # return int(torch.tensor(probs_out).argmax())
