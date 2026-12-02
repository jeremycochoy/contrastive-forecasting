# The Timestral backbone with query tokens gives lower GM-MASE and GM-CRPS than our backbone

With both losses, the Timestral backbone with query tokens scores far below dark green and tau 0.3 of our backbone at every scored stop. The short-term scores come near our best Timestral-5M training, and the medium-term and long-term distances to the 2 Timestral-5M levels stay large.

## Scores by term

![](plots/scores_by_term.png)
*GM-MASE (top) and GM-CRPS (bottom) at each stop, with the resblock head: all 97 GIFT-Eval configurations, then the short (55), medium (21) and long (21) terms (`scripts/plot_scores_terms.py`).*

The 2 dashed Timestral-5M levels read 8,192 values of context, and our runs read 1,024.

| Line | Stop | GM-MASE | GM-CRPS | Gap MASE | Gap CRPS |
|---|---|---|---|---|---|
| Timestral backbone, L_align, horizons 1 to 8 | 10k | 0.868 | 0.610 | −0.151 | −0.094 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 8 | 10k | 0.895 | 0.621 | −0.125 | −0.083 |
| Timestral backbone, L_align, horizons 1 to 4 (stopped after its 100k save) | 100k | 0.848 | 0.594 | −0.095 | −0.068 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 4 (stopped at step 22,848) | 10k | 0.889 | 0.627 | −0.130 | −0.078 |
| Our backbone, L_align (dark green, mean of 2 seeds) | 10k, 100k | 1.019, 0.943 | 0.704, 0.661 | | |
| Our backbone, joint loss tau 0.3 | 10k, 100k | 0.993, 0.952 | 0.699, 0.677 | | |
| Our best Timestral-5M training (value space, at 166k) | — | 0.800 | 0.541 | | |
| Released Timestral-5M (value space) | — | 0.715 | 0.486 | | |

*The gap: the run minus the dark green mean at the same stop. The noise of the verdict rule: 0.0186 GM-MASE, 0.0105 GM-CRPS (`results/score_table.txt`).*

All scores use the latent rollout (B4), because the user removed the advance decode: "We never use the values as input."

## The parts of the training loss

![](plots/loss_parts.png)
*The weighted parts of the training loss of the 2 runs with horizons 1 to 8, stacked, in geometric step bins (`scripts/plot_loss_parts.py`).*

From about step 1,000 on, the pooled forecast term gives most of the loss in both runs.

## The stopped runs

The user stopped the 2 runs with blocks of 1 to 4 patches because the blocks were too short: "we should have potentially full context C (is it 1024 or 4096 ?) divided by 16: so C/16 blocks, so there should be this number minus 1 quries token", and "If you ar enot doing this then likely we have to stop and redo the runs." Their scores are the 2 "horizons 1 to 4" lines of the figure and of the table above.

## What the PR adds

- `--arch timestral`: the asinh input squash with the sliding mean, the Timestral blocks (RMSNorm, RoPE, attention gate, SwiGLU) with our convolution of kernel 3, the Timestral normalization and the 21 quantiles.
- One flag for each block of our model: `--patch-embedding`, `--norm`, `--qk-norm`, `--attn-out-norm`, `--block-norm`, `--ffn`, `--dropout`, `--dropkey`, `--time-scale-embedding`, `--mup`.
- `--query-tokens` with `--forecast-block` (8 on the Timestral backbone): random blocks of 1 to 8 patches tile each window, and one pooled term of each loss reads all the query tokens.
- The new defaults of all trainings: no DropKey, no time-scale embedding, and the resblock reconstruction head.

| Check | Artefact | Result |
|---|---|---|
| Parity with the Timestral code | `results/parity.txt` | largest difference 4.77e-07, PASS |
| The data mix against the recipe | `results/mix_check.txt` | the default `--mix timestral` is the composite recipe, PASS |
| The test suite on the box | `results/tests_box.txt` | 63 passed, 3 skipped (code `f7afc6e3`) |
| The first 2,000 steps of each run | `results/run3/first_2000_steps.txt`, `results/run4/first_2000_steps.txt` | 0 NaN or inf values, the weighted parts give the loss |

![](plots/data_check.png)
*The first batch of the loader: 204 real, 26 composite and 26 crossfade rows of 1,024 values, with the mixup blends at probability 0.3 (`results/data_check.txt`).*

## The boxes and the saves

The 2 training boxes leave through one outbound IP and the anonymous Hub limit stalled both runs, so the user put a read token on each box: "Give the box a token. We have two tokens on different accounts." The user, on the per-GB data prices of the rented boxes: "The data cost is for the machine!!!"

| Box | GPU | Place | USD/h | Data, USD/GB | Runs |
|---|---|---|---|---|---|
| cf-513 (vast 63561833) | RTX 5090 | South Korea | 0.5044 | 0.0052 | the 2 stopped runs, then L_align, horizons 1 to 8 |
| cf-513b (vast 63711520) | RTX 5090 | Taiwan | 0.6513 | 0.0013 | joint loss tau 0.3, horizons 1 to 8, steps 1 to 8,670 |
| cf-513c (vast 63723533) | RTX 5090 | South Korea | 0.5044 | 0.0052 | joint loss tau 0.3, horizons 1 to 8, from its 5k save |

- The saves on S3: `manual/cf_runs/cf-513/<run>/ckpt/` (the stops, with the optimizer file of each scored stop) and `heads/` (the resblock head of each stop), md5 = ETag (`results/run3/s3_pair_check_10k.txt`, `results/run4/s3_pair_check_r2_10k.txt`, `results/s3_pair_check_100k.txt`).
- The Hub token of each box: `/root/.cf513_hf_token`, mode 600, from 2 accounts (`results/elisa_logs/token_r3.log`).

## Setup

```bash
# code 1080cb66, one run on one RTX 5090 box, stop by hand after the 100k save
python3 train.py --arch timestral --query-tokens --steps 166000 --run-name timestral_dhf8_align
python3 train.py --arch timestral --query-tokens --steps 166000 --loss contrastive --run-name timestral_dhf8_tau03
```

- Batch 256, context 1,024 values (64 patches of 16), learning rate 0.001, EMA tau ramp over `--steps 166000`.
- The stopped runs: the same commands with the run names `timestral_query_align` and `timestral_query_tau03`, on the code with blocks of 1 to 4 patches.
- Scores: the resblock head at each stop, then B4 on the 97 GIFT-Eval configurations (`results/scores.csv`). The score code of the stopped runs is `f1038995`, that of the horizons 1 to 8 is `1080cb66`.
- References: dark green (2 seeds), tau 0.3, no DropKey and no time-scale embedding, from `reports/2026-11-28_reconstruction_head/results/step4_scores.csv`. The 2 Timestral-5M levels: `results/timestral_refs.csv`.
