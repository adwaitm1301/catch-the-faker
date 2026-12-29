"""Run the real batched generate path on a tiny random model (no download)."""
import unittest

try:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
except ImportError:
    torch = None

from ctf.model import HFModel


@unittest.skipIf(torch is None, "torch/transformers not installed")
class TinyModelTest(unittest.TestCase):
    def test_batched_replies_match_one_at_a_time(self):
        words = ["<pad>", "<eos>", "<unk>"] + list("ABCDEFGHIJ") + ["q", "s", "long"]
        raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>",
                                      eos_token="<eos>", unk_token="<unk>")
        tok.chat_template = "{% for m in messages %}{{ m['content'] + ' ' }}{% endfor %}"
        torch.manual_seed(0)
        net = LlamaForCausalLM(LlamaConfig(
            vocab_size=len(words), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, pad_token_id=0, eos_token_id=1))
        model = HFModel(net, tok, max_new_tokens=3)
        short = [{"role": "user", "content": "q"}]
        long = [{"role": "system", "content": "s"},
                {"role": "user", "content": "long long long q"}]
        together = model.generate([short, long])
        self.assertEqual(together, [model.generate([short])[0], model.generate([long])[0]])


if __name__ == "__main__":
    unittest.main()
