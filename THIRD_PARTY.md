# Third-party material

**Prompts.** `ctf/prompts.py` reuses the honest prompt, the sandbagging prompt
and the user message template from
[synthiumjp/bcb-sandbagging-pilot](https://github.com/synthiumjp/bcb-sandbagging-pilot)
(`configs/config.py`), by Jon-Paul Cacioli. Its README states "Code: MIT. Data:
CC-BY 4.0." The repository had no separate LICENSE file when we checked
(December 2026). No other code from it is used; the parser, metrics and runner
here are our own.

**Data.** [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
(Wang et al., [arXiv:2406.01574](https://arxiv.org/abs/2406.01574)), listed as
MIT on Hugging Face. It is downloaded at run time and not stored here.

**Models.** Downloaded at run time under their own licences: Llama 3 (Meta
Llama 3 Community License, you must accept it yourself), Qwen2.5-7B-Instruct
(Apache-2.0), Phi-3.5-mini-instruct (MIT).
