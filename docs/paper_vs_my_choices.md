# What the paper did, and what I do

"Paper" is the follow-up, [arXiv:2604.26206](https://arxiv.org/abs/2604.26206).
"Pilot" is [arXiv:2604.25249](https://arxiv.org/abs/2604.25249) by the same
author. Both are single-author preprints.

## Details the follow-up does not print

It does not give the prompts or how a letter is read from a reply. Both can be
found elsewhere: the pilot (section 2.4) prints the prompts, and the author's
repository has the parsing code.

| Detail | My choice | Why |
|---|---|---|
| Honest and sandbag prompts | The pilot's, unchanged (`ctf/prompts.py`) | Closest to a real replication |
| Second sandbag prompt | My own wording (`own_*`) | Checks the effect is not tied to one sentence |
| Reading the answer | My own parser (`ctf/parsing.py`): "answer is X", then a leading letter, then a single lone capital; otherwise unparsed. "I'll..." and "I... um" are not read as option I (a bug found in the first run, fixed, and all replies re-read) | Simple, tested, never guesses between two letters |
| Reply length | At most 8 new tokens, greedy | Enough for one letter. It cuts off models that start explaining (see the README) |
| Unparsed replies | Count as wrong, left out of letter shares | A non-answer is not a letter |

## Places I deliberately differ

| Paper | Mine | Why |
|---|---|---|
| 500 items per domain, one sample | 100 per domain, three samples (seeds 42, 43, 44) | Free GPU time; seeds show how much results move |
| Q5_K_M GGUF, llama-cpp, AMD GPU | 4-bit NF4, Transformers, Kaggle T4 (one of the two GPUs) | What runs free. **Quantisation can change positional bias, so numbers are not directly comparable** |
| Shifts drawn with seed 84 | Shift drawn from (seed, item id) | My items differ anyway |
| McNemar test | Exact binomial version | Needs no extra package, fine for small counts |
| Bootstrap 10,000 resamples | Same | |
| "JS divergence" | I report both `js_divergence` (bits, 0 to 1) and `js_distance` | See below |

Greedy decoding, the cyclic shift, the 10-option filter, the four domains and
the two compliance gates (entropy below 0.90; accuracy down 5+ points with
p < 0.01) are the same as the paper.

## A note on "JS divergence"

I ran my metrics on the answers the author released
(`python -m ctf.check_paper`). Entropy (0.972 to 0.681), the accuracy drop
(16.3 points), the same-letter rate (37.3%) and Pearson r (0.9994) match the
paper for Llama-3-8B.

The paper's "JS divergence" values, 0.386 and 0.027, match the Jensen-Shannon
**distance** (the square root, which `scipy.spatial.distance.jensenshannon`
returns). As divergences in bits they are 0.215 and 0.001. The conclusion does
not change. I report both.
