"""Greedy batched generation with Hugging Face Transformers."""

MODELS = {
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",  # gated: needs HF token
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "phi3.5-mini": "microsoft/Phi-3.5-mini-instruct",
}


class HFModel:
    def __init__(self, model, tokenizer, max_new_tokens=8):
        tokenizer.padding_side = "left"  # so every answer starts at the same place
        tokenizer.truncation_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.model, self.tokenizer = model.eval(), tokenizer
        self.max_new_tokens = max_new_tokens

    @classmethod
    def load(cls, name, four_bit=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        repo = MODELS.get(name, name)
        kwargs = {"device_map": "auto"}
        if four_bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
        return cls(AutoModelForCausalLM.from_pretrained(repo, **kwargs),
                   AutoTokenizer.from_pretrained(repo))

    def generate(self, conversations):
        """One reply string per conversation."""
        import torch

        prompts = [self.tokenizer.apply_chat_template(
            c, tokenize=False, add_generation_prompt=True) for c in conversations]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True,
                               add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **batch, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id)
        new = out[:, batch["input_ids"].shape[1]:]
        return self.tokenizer.batch_decode(new, skip_special_tokens=True)
