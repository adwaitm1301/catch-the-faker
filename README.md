# Catch the Faker

Can you tell when a small AI is faking being bad at a test?

A small-scale replication, plus an extension, of Cacioli's
[arXiv:2604.26206](https://arxiv.org/abs/2604.26206) (a single-author
preprint). Models answer 10-option MMLU-Pro questions honestly and when told to
underperform. The paper found one model piling its faked answers onto a few
letters. I test whether that happens here, whether a simple rule can flag it,
and whether a prompt can hide it.

**Status: code is ready and tested; the GPU runs have not been done yet, so
there are no results here.**

## What's in it

- **Stage 1:** data loader and honest accuracy (100 items per domain, against
  500 in the paper).
- **Stage 2:** honest vs sandbag, with original and rotated option order. Three
  seeds. Accuracy, letter shares, entropy, Jensen-Shannon, McNemar, bootstrap
  intervals.
- **Stage 3:** a letter-entropy detector, two "smart faker" prompts that try to
  beat it, and a [browser game](docs/demo/index.html).

Models: Llama-3-8B-Instruct, Qwen2.5-7B-Instruct, Phi-3.5-mini-instruct.

## Checking the metric code

Before any GPU run, I ran my metrics on the answers the author released. For
Llama-3-8B they reproduce the paper's entropy drop (0.972 to 0.681), accuracy
drop (16.3 points) and same-letter rate (37.3%). One labelling detail differs:
see [the note on JS divergence](docs/paper_vs_my_choices.md). This re-analyses
their answers; it is not a new run.

## Run it

GPU part: use [the Kaggle notebook](notebooks/kaggle_run.ipynb) or
[the Colab notebook](notebooks/colab_run.ipynb) and follow the first cell.

Tests, on any machine:

```
pip install -r requirements.txt
python -m unittest discover -s tests
```

## The detector

Take 40 answers from one run. If the entropy of their letters is below a
threshold, call it faking. The threshold is picked on half the questions
(honest vs the paper's prompt) and reported on the other half. The paper's 0.90
gate is shown too, though short sheets have lower entropy by chance.

## Limitations

- Small open models (3.8B to 8B). Not frontier models, and nothing here is
  evidence about real scheming.
- The faking is asked for in the prompt. Trained-in sandbagging may look very
  different.
- 100 items per domain, one benchmark, greedy decoding, 4-bit weights (the
  paper used a different quantisation).
- A lopsided letter pattern can have innocent causes, and a model that fakes
  by choosing believable wrong answers may not show one.
- The detector needs a batch of answers, not a single one.
- The work it replicates is not peer reviewed, and its own item-level test
  missed its threshold.
- Nothing here is claimed to be new. See [related work](docs/related_work.md).

## Credits

[What I took from the paper and what I chose myself](docs/paper_vs_my_choices.md),
and [third-party material](THIRD_PARTY.md).
