# The Timestral backbone with query tokens gives lower GM-MASE and GM-CRPS than our backbone

The Timestral backbone with query tokens scores below our L_align (dark green) and joint-loss (tau 0.3) references at each stop, by more than the verdict-rule noise. On the short term, the L_align run with horizons 1 to 4 reaches or passes our best Timestral-5M training.

![](plots/scores_by_term.png)
*GM-MASE and GM-CRPS at each stop, for all configurations and for each term.*

The query tokens are learned vectors: the query token of a patch gives the forecast latent of that patch. "Horizons 1 to 8" names the runs that train on random blocks of 1 to 8 patches, and "horizons 1 to 4" the runs with blocks of 1 to 4 patches. The terms split the 97 GIFT-Eval configurations into 55 short, 21 medium and 21 long. The Timestral-5M references use a longer context than our runs. All scores use B4, the latent rollout: the forecaster rolls the latents out one patch at a time, and the resblock head (a stack of residual blocks) gives the quantiles of each next patch. The user removed the advance decode: "We never use the values as input."

## The parts of the training loss

![](plots/loss_parts.png)
*The weighted parts of the training loss, horizons 1 to 8.*

Each panel stacks the weighted parts, averaged in bins on a logarithmic step scale. L_align is the cosine distance of the forecast latent to the teacher latent of the next patch, and L_rep is an InfoNCE of the latent against its teacher latent. The joint loss is one InfoNCE fraction with the forecast pair and the representation pair in the numerator, at the temperature tau 0.3. SIGReg on e and on h is the distance of the patch embeddings e and of the latents h to an isotropic Gaussian. "40 × L_align" gives more than half of the loss from step 303 on, and "4 × joint loss, tau 0.3" from step 136 on.

## The data check

![](plots/data_check.png)
*The first batch of the loader, by row type.*

The batch has 204 real, 26 composite and 26 crossfade rows of 1,024 values, and the training blends a batch with the mixup probability 0.3 (`results/data_check.txt`). A composite row is synthetic (ARMA series and waves, TimesFM style), and a crossfade row blends 2 rows of the step. A mixup panel shows the blend (dark) and its 2 parents (gray).

## The stopped runs

The user stopped the 2 runs with blocks of 1 to 4 patches because the blocks were too short: "we should have potentially full context C (is it 1024 or 4096 ?) divided by 16: so C/16 blocks, so there should be this number minus 1 quries token", and "If you ar enot doing this then likely we have to stop and redo the runs."

## The score table

Each difference is the run's score minus the mean of dark green (2 seeds) at the same stop. The verdict rule reads the training noise: 0.0186 GM-MASE and 0.0105 GM-CRPS (`results/score_table.txt`). The 2 Timestral-5M rows are in value space: the model forecasts the values, not the latents.

| Model and loss | Stop (training steps) | Context | GM-MASE | GM-CRPS | GM-MASE difference | GM-CRPS difference |
|---|---|---|---|---|---|---|
| Timestral backbone, L_align, horizons 1 to 8 | 10k | 1,024 | 0.868 | 0.610 | −0.151 | −0.094 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 8 | 10k | 1,024 | 0.895 | 0.621 | −0.125 | −0.083 |
| Timestral backbone, L_align, horizons 1 to 4 (stopped after its 100k save) | 100k | 1,024 | 0.848 | 0.594 | −0.095 | −0.068 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 4 (stopped at step 22,848) | 10k | 1,024 | 0.889 | 0.627 | −0.130 | −0.078 |
| Our backbone, L_align (dark green, mean of 2 seeds) | 10k, 100k | 1,024 | 1.019, 0.943 | 0.704, 0.661 | | |
| Our backbone, joint loss tau 0.3 | 10k, 100k | 1,024 | 0.993, 0.952 | 0.699, 0.677 | | |
| Our best Timestral-5M training (value space, at 166k) | — | 8,192 | 0.800 | 0.541 | | |
| Released Timestral-5M (value space) | — | 8,192 | 0.715 | 0.486 | | |

## The checks

| Check | Evidence file | Result |
|---|---|---|
| Parity with the Timestral code | `results/parity.txt` | largest difference 4.77e-07, PASS |
| The data mix against the recipe | `results/mix_check.txt` | the default `--mix timestral` is the composite recipe, PASS |
| The test suite (code `b08318fa`) | `results/tests_b08318fa.txt` | 83 passed in 45 s, no skip |
| First 2,000 training steps of each run | `results/run3/first_2000_steps.txt`, `results/run4/first_2000_steps.txt` | 0 NaN or infinite values, weighted components sum to the total loss |

## Setup

```bash
# code 1080cb66, one run on one RTX 5090 server, stop by hand after the 100k save
python3 train.py --arch timestral --query-tokens --steps 166000 --run-name timestral_dhf8_align
python3 train.py --arch timestral --query-tokens --steps 166000 --loss contrastive --run-name timestral_dhf8_tau03
```

- Training settings:
  - Batch size: 256
  - Context: 1,024 values (64 patches of 16 values)
  - Learning rate: 1e-3
  - EMA tau: a linear ramp of the teacher momentum from 0.99995 to 1 over `--steps 166000`
- Stopped runs: the same commands with run names `timestral_query_align` and `timestral_query_tau03`, using code with blocks of 1 to 4 patches.
- Scores: at each stop, we train a resblock head and evaluate with B4 on the 97 GIFT-Eval configurations (`results/scores.csv`). Evaluation code: `f1038995` for the stopped runs and `1080cb66` for the runs with horizons 1 to 8.
- Reference scores for dark green (2 seeds), joint loss (tau 0.3), no DropKey, and no time-scale embedding: `reports/2026-11-28_reconstruction_head/results/step4_scores.csv`. Timestral-5M reference scores: `results/timestral_refs.csv`.

## Code

- The `--arch timestral` option uses asinh input scaling, a sliding mean, Timestral blocks (RMSNorm, RoPE, attention gate, SwiGLU), our kernel-3 convolution, Timestral normalization, and 21 quantiles.
- Options for individual model components: `--patch-embedding`, `--norm`, `--qk-norm`, `--attn-out-norm`, `--block-norm`, `--ffn`, `--dropout`, `--dropkey`, `--time-scale-embedding`, `--mup`.
- `--query-tokens` uses learned query vectors with `--forecast-block 8`: random blocks of 1 to 8 patches cover each window, and each loss averages over all query tokens.
- Default settings for all training runs: no DropKey, no time-scale embedding, and the resblock reconstruction head.

## Training servers and checkpoints

The user put a read token on each server: "Give the box a token. We have two tokens on different accounts." The user, on the per-GB data prices: "The data cost is for the machine!!!"

| Server | GPU | Location | Rental cost (USD/h) | Data cost (USD/GB) | Runs |
|---|---|---|---|---|---|
| cf-513 (vast 63561833) | RTX 5090 | South Korea | 0.5044 | 0.0052 | the 2 stopped runs, then L_align, horizons 1 to 8 |
| cf-513b (vast 63711520) | RTX 5090 | Taiwan | 0.6513 | 0.0013 | joint loss tau 0.3, horizons 1 to 8, steps 1 to 8,670 |
| cf-513c (vast 63723533) | RTX 5090 | South Korea | 0.5044 | 0.0052 | joint loss tau 0.3, horizons 1 to 8, from its 5k save |

S3 files (MD5 matches ETag): `manual/cf_runs/cf-513/<run>/ckpt/` holds the saves, with the optimizer file of each scored save, and `heads/` holds the resblock head of each save (`results/run3/s3_pair_check_10k.txt`, `results/run4/s3_pair_check_r2_10k.txt`, `results/s3_pair_check_100k.txt`).
