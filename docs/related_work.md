# Related work

Found by web and alphaXiv search in December 2026. Titles and first authors
were checked on arXiv. This is not a full review, and nothing here is claimed
to be new.

| Paper | What it does | Needs model internals? |
|---|---|---|
| van der Weij et al., [2406.07358](https://arxiv.org/abs/2406.07358) | Shows models can be prompted or fine-tuned to underperform on purpose | - |
| Tice et al., [2412.01784](https://arxiv.org/abs/2412.01784) | Adds noise to weights; sandbagging models can improve | Yes |
| Li et al., [2508.00943](https://arxiv.org/abs/2508.00943) | Sandbagging that gets past chain-of-thought monitors | - |
| Taylor et al., [2512.07810](https://arxiv.org/abs/2512.07810) | Red team vs blue team auditing game; found no reliable single detector | Tried both |
| Cacioli, [2604.25249](https://arxiv.org/abs/2604.25249), [2604.26206](https://arxiv.org/abs/2604.26206), [2604.27249](https://arxiv.org/abs/2604.27249) | Letter-position collapse under prompted sandbagging (what I replicate) | No |
| Soopal et al., [2611.14950](https://arxiv.org/abs/2611.14950) | Retrains sandbagging to beat a detector, and it does | Tried both |
| Duddu et al., [2611.20459](https://arxiv.org/abs/2611.20459) | Builds sandbagging models designed to evade audits | Tried both |
| Ta et al., [2612.19345](https://arxiv.org/abs/2612.19345) | AI agents run the auditing game; audits were unreliable | Tried both |

The idea behind my "smart faker" (attack your own detector) is already well
studied, in stronger forms that retrain the model. Mine only changes the prompt.
