# The Timestral backbone with L_align and a window of 4,096 values matches our best Timestral-5M training on GM-MASE

At each stop from 10k to 75k, each window 4,096 run (at the full window) scores below the window 1,024 run with the same loss, beyond the noise thresholds (0.0186 GM-MASE, 0.0105 GM-CRPS). The L_align run reaches GM-MASE 0.801 at 25k (our best Timestral-5M training: 0.800) and GM-CRPS 0.553 at 75k (0.541), and released Timestral-5M stays lower (0.715 / 0.486).

![](plots/scores_by_term.png)
*GM-MASE and GM-CRPS for all configurations and for each term, at the stops 10k, 25k, 50k and 75k for the window 4,096 runs, and 10k, 25k, 50k, 75k and 100k for the other runs.*

- The query tokens are learned vectors: the query token of a patch gives the forecast latent of that patch.
- The run labels "horizons 1 to N" give the random training-block lengths in patches: blocks of 1 to 8 patches at a window of 1,024 values (64 patches of 16 values), blocks of 1 to 32 patches at a window of 4,096 values (256 patches).
- The terms split the 97 GIFT-Eval configurations into 55 short, 21 medium and 21 long.
- The Timestral-5M references use a longer context than our runs.
- All scores use B4 (latent rollout): the forecaster reuses predicted latents patch by patch, and the resblock head (a stack of residual blocks) predicts patch quantiles. The user removed the advance decode:

"We never use the values as input."

## The 2 runs with a window of 4,096 values

After the window 1,024 runs, the user chose to repeat both losses from zero with rows of 4,096 values: "It would make sense to redo both with 4096 once they are finished. OK? It may improve the score." and "Our patch are still 16 values." Both runs stopped right after their 80k save, to cut the data cost of about 215 GB for each hour and each server (0.0052 USD/GB).

| Stop | L_align, horizons 1 to 32, window 4,096 | with `--context 1024` | L_align, horizons 1 to 8 | Joint loss tau 0.3, horizons 1 to 32, window 4,096 | with `--context 1024` | Joint loss tau 0.3, horizons 1 to 8 |
|---|---|---|---|---|---|---|
| 10k | 0.8287 / 0.5696 | 0.8588 / 0.5929 | 0.8682 / 0.6099 | 0.8614 / 0.5918 | 0.8773 / 0.6048 | 0.8945 / 0.6214 |
| 25k | 0.8010 / 0.5578 | 0.8328 / 0.5768 | 0.8600 / 0.6035 | 0.8295 / 0.5785 | 0.8568 / 0.5953 | 0.9430 / 0.6598 |
| 50k | 0.8143 / 0.5586 | 0.8368 / 0.5856 | 0.8441 / 0.5915 | 0.8510 / 0.5958 | 0.8689 / 0.6055 | 1.0004 / 0.7053 |
| 75k | 0.8158 / 0.5529 | 0.8366 / 0.5743 | 0.8445 / 0.5893 | 0.8748 / 0.5981 | 0.8837 / 0.6096 | 1.0339 / 0.7208 |

*GM-MASE / GM-CRPS at each stop (B4, `results/scores.csv`), with the window 1,024 runs at the same stops.*

From 25k to 75k, the L_align run moves +0.0148 GM-MASE and −0.0049 GM-CRPS, inside the noise thresholds, and the joint loss run moves +0.0453 and +0.0196, outside them. At 75k, against the window 1,024 run with the same loss, the L_align ratios are 0.966 GM-MASE and 0.938 GM-CRPS, and the joint loss ratios are 0.846 and 0.830 (`results/per_config_75k_run5_run6.txt`). The L_align gain is on the long and medium terms (MASE ratios 0.889 and 0.908, lower on 17 of 21 configurations in each), with a short term 2 % higher. With `--context 1024`, the 75k L_align ratios are 0.991 and 0.975: most of the gain needs the longer context.

## The window 1,024 runs at their 100k stop

L_align reaches its lowest GM-MASE at 50k and 75k, then worsens at 100k. For joint loss tau 0.3, both scores worsen at each stop after 10k and exceed dark green (our L_align reference) from 50k onward.

## The parts of the training loss

![](plots/loss_parts.png)
*The weighted parts of the training loss: the window 1,024 runs (top, to 100k) and the window 4,096 runs (bottom, to 80k), with a line at the switch to the fast code.*

Each panel stacks the weighted parts, averaged in bins on a logarithmic step scale. L_align is 2 minus 2 times the cosine similarity between the forecast latent and the next-patch teacher latent. L_rep applies InfoNCE to each latent and its teacher latent. The joint loss is one InfoNCE fraction with the forecast pair and the representation pair in the numerator, at the temperature tau 0.3. SIGReg on e and on h is the distance of the patch embeddings e and of the latents h to an isotropic Gaussian. "40 × L_align" gives more than half of the loss from step 303 on, and "4 × joint loss, tau 0.3" from step 136 on. The window 4,096 parts have the same shape and level as the window 1,024 parts of the same loss. Each part continues at its level across the switch line.

## The data check

![](plots/data_check.png)
*The first batch of the loader, by row type.*

The batch contains 204 real, 26 composite and 26 crossfade rows of 1,024 values, with mixup probability 0.3 (`results/data_check.txt`). A composite row is synthetic (ARMA series and waves, TimesFM style), and a crossfade row blends 2 rows from the same batch. A mixup panel shows the blend (dark) and its 2 parents (gray).

## The stopped runs

The user stopped the 2 runs with blocks of 1 to 4 patches because the blocks were too short: "we should have potentially full context C (is it 1024 or 4096 ?) divided by 16: so C/16 blocks, so there should be this number minus 1 quries token", and "If you ar enot doing this then likely we have to stop and redo the runs."

## The switch to the fast code

The user: "I think you want to immediately merge the code, then work to write a version of the code identique same numbers but around 10x faster (or at least 2x faster) and benchmark and prov it's faster, then switch the box to this new version of the code." The fast code `0ea3a758` has the same math, with Triton kernels for the series negatives and the SIGReg sums, and compiled layers. The joint loss run changed to the fast code at its 25k save, and the L_align run at its 30k save. Each check ran on the run's RTX 5090, at 256 rows of 4,096 values (`results/speed/switch/switch_summary.tsv`). A head training ran on the same GPU during the speed measurements.

| Check at the switch save | Joint loss tau 0.3, at 25k | L_align, at 30k |
|---|---|---|
| Relative L2 gradient difference, fast code against old code (‖fast − old‖ / ‖old‖) | 7.5e-4 | 7.5e-3 |
| Relative L2 gradient difference, old code bf16 against fp32 (the bf16 rounding) | 1.4e-3 | 7.3e-3 |
| Speed of the old code (steps/s, 2 measurements) | 0.43, 0.37 | 0.54, 0.53 |
| Speed of the fast code (steps/s, 2 measurements) | 1.60, 1.42 | 2.09, 1.88 |
| Peak memory of one old-code step (MiB) | 20,140 | 20,136 |
| Peak memory of one fast-code step (MiB) | 14,390 | 13,860 |
| First steps after the switch | 600 steps, 0 NaN or infinite values | 718 steps, 0 NaN or infinite values |
| Mean loss shift after the switch (in old-code standard deviations) | −0.03 | −0.26 |

The gradient difference between the 2 codes has the size of the bf16 rounding of the old code. The stops 50k and 75k are the first scores after the switch. Three checks let the report compare stops across the switch: the table above, the head code check (`results/speed/head_pair.txt`: the same Hub rows for 150 steps, largest relative loss difference 1.4e-05), and `score.py`, which the fast code does not change.

## The score table

Each difference is the run's score minus the mean of dark green (2 seeds) at the same stop. The verdict rule uses training-noise thresholds of 0.0186 for GM-MASE and 0.0105 for GM-CRPS (`results/score_table.txt`). Context 1,024 for a window 4,096 run: the same save, scored with the last 1,024 values (`--context 1024`). The 2 Timestral-5M rows are in value space: the model forecasts the values, not the latents.

| Model and loss | Stop (training steps) | Context | GM-MASE | GM-CRPS | GM-MASE difference | GM-CRPS difference |
|---|---|---|---|---|---|---|
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 25k | 4,096 | 0.801 | 0.558 | −0.169 | −0.120 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 25k | 1,024 | 0.833 | 0.577 | −0.137 | −0.101 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 75k | 4,096 | 0.816 | 0.553 | −0.131 | −0.109 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 75k | 1,024 | 0.837 | 0.574 | −0.110 | −0.088 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 32, window 4,096 | 25k | 4,096 | 0.830 | 0.579 | −0.141 | −0.100 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 32, window 4,096 | 25k | 1,024 | 0.857 | 0.595 | −0.113 | −0.083 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 32, window 4,096 | 75k | 4,096 | 0.875 | 0.598 | −0.072 | −0.064 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 32, window 4,096 | 75k | 1,024 | 0.884 | 0.610 | −0.063 | −0.052 |
| Timestral backbone, L_align, horizons 1 to 8 | 50k | 1,024 | 0.844 | 0.591 | −0.106 | −0.072 |
| Timestral backbone, L_align, horizons 1 to 8 | 75k | 1,024 | 0.844 | 0.589 | −0.102 | −0.073 |
| Timestral backbone, L_align, horizons 1 to 8 | 100k | 1,024 | 0.853 | 0.596 | −0.090 | −0.066 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 8 | 10k | 1,024 | 0.895 | 0.621 | −0.125 | −0.083 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 8 | 100k | 1,024 | 1.085 | 0.774 | +0.142 | +0.113 |
| Timestral backbone, L_align, horizons 1 to 4 (stopped after its 100k save) | 100k | 1,024 | 0.848 | 0.594 | −0.095 | −0.068 |
| Timestral backbone, joint loss tau 0.3, horizons 1 to 4 (stopped at step 22,848) | 10k | 1,024 | 0.889 | 0.627 | −0.130 | −0.078 |
| Our backbone, L_align (dark green, mean of 2 seeds) | 10k, 100k | 1,024 | 1.019, 0.943 | 0.704, 0.661 | | |
| Our backbone, joint loss tau 0.3 | 10k, 100k | 1,024 | 0.993, 0.952 | 0.699, 0.677 | | |
| Our best Timestral-5M training (value space, at 166k) | — | 8,192 | 0.800 | 0.541 | | |
| Released Timestral-5M (value space) | — | 8,192 | 0.715 | 0.486 | | |

## The checks

| Check | Evidence file | Result |
|---|---|---|
| Parity with the Timestral code | `results/parity.txt`, and `results/window4096/parity_fused.txt` for the fused attention kernel | largest difference 4.77e-07, PASS |
| The data mix against the recipe | `results/mix_check.txt` | the default `--mix timestral` is the composite recipe, PASS |
| The test suite (code `b08318fa`) | `results/tests_b08318fa.txt` | 83 passed in 45 s, no skip |
| The test suite (code `76227923`) | `results/tests_76227923.txt` | 103 passed, no skip |
| The test suite (fast code `0ea3a758`) | `results/speed/switch/tests_0ea3a758.txt` | 118 passed in 71 s, no skip |
| The stop of each window 4,096 run | `results/stops_check_w4096.txt` | each trainer stopped right after its 80k save, and each stop from 10k to 75k has its head and its 2 B4 scores, ALL CHECKS PASS |
| The 80k save of each window 4,096 run in S3 | `results/run5/s3_pair_check_80k.txt`, `results/run6/s3_pair_check_80k.txt` | md5 = ETag, the backbone and optimizer files load at step 80,000, all values finite, PASS |
| All S3 files of each window 4,096 run | `results/run5/s3_complete_check.txt`, `results/run6/s3_complete_check.txt` | COMPLETE, 24 of 24 files for each run |
| First 2,000 training steps of each run | `first_2000_steps.txt` in `results/run3/` to `results/run6/` | 0 NaN or infinite values, weighted components sum to the total loss |
| The GPU check before each window 4,096 run | `results/run5/gpu_check/gpu_check.txt`, `results/run6/gpu_check/gpu_check.txt` | one backbone training step while head training runs, each with 256 rows of 4,096 values: sums of peak memory use of 28,354 and 28,358 MiB out of 32,607 MiB, PASS |
| The first save (5k) of each window 4,096 run | `results/run5/first_save_check/first_save_check.txt`, `results/run6/first_save_check/first_save_check.txt` | the backbone and optimizer files load, and the raw B4 values are finite at both contexts (0 NaN or infinite values in 854,077,959 values), PASS |

## Setup

```bash
# code 1080cb66, one run on one RTX 5090 server, stop by hand after the 100k save
python3 train.py --arch timestral --query-tokens --steps 166000 --run-name timestral_dhf8_align
python3 train.py --arch timestral --query-tokens --steps 166000 --loss contrastive --run-name timestral_dhf8_tau03

# code 76227923, from zero, the window of 4,096 values
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name timestral_w4096_align
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --run-name timestral_w4096_tau03

# fast code 0ea3a758: the same command, plus --resume with the switch save. Each run
# stopped right after its 80k save (results/elisa_logs/set_stop_k_80_<run>.log).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name timestral_w4096_align --resume checkpoints/timestral_w4096_align_30k.pth
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --run-name timestral_w4096_tau03 --resume checkpoints/timestral_w4096_tau03_25k.pth
```

- Training settings:
  - Batch size: 256
  - Context: 1,024 values (64 patches of 16 values), or 4,096 values (256 patches) with `--window 4096`
  - Learning rate: 1e-3
  - EMA tau: a linear ramp of the teacher momentum from 0.99995 to 1 over `--steps 166000`
  - Speed of a window 4,096 run with the old code `76227923`: 0.73 steps/s alone on an RTX 5090 (`results/run5/logs/train.log`)
  - Speed of a window 4,096 run with the fast code `0ea3a758`: 2.66 to 2.71 steps/s alone on an RTX 5090 (`results/run5/logs/train.log`, `results/run6/logs/train.log`)
- Stopped runs: the same commands with run names `timestral_query_align` and `timestral_query_tau03`, using code with blocks of 1 to 4 patches.
- Scores: at each stop, we train a resblock head and evaluate with B4 on the 97 GIFT-Eval configurations (`results/scores.csv`). Evaluation code: `f1038995` for the stopped runs, `1080cb66` for the runs with horizons 1 to 8, and for the window 4,096 runs (the full window and `--context 1024`) `76227923` at the stops 10k and 25k and `0ea3a758` at the stops 50k and 75k.
- Reference scores for dark green (2 seeds), joint loss (tau 0.3), no DropKey, and no time-scale embedding: `reports/2026-11-28_reconstruction_head/results/step4_scores.csv`. Timestral-5M reference scores: `results/timestral_refs.csv`.

## Code

- The `--arch timestral` option uses asinh input scaling, a sliding mean, Timestral blocks (RMSNorm, RoPE, attention gate, SwiGLU), our kernel-3 convolution, Timestral normalization, and 21 quantiles.
- Options for individual model components: `--patch-embedding`, `--norm`, `--qk-norm`, `--attn-out-norm`, `--block-norm`, `--ffn`, `--dropout`, `--dropkey`, `--time-scale-embedding`, `--mup`.
- `--query-tokens` uses learned query vectors: random blocks of 1 to `--forecast-block` patches cover each window. The default block limit is 12.5 % of the window's patches. L_align and the joint loss each have one term over all query tokens.
- `--window 4096` trains on rows of 4,096 values. From code `76227923` on, the time attention uses a fused kernel at each window, with the same math (`results/window4096/parity_fused.txt`, `results/window4096/memory_speed_fused.txt`).
- Default settings for all training runs: no DropKey, no time-scale embedding, and the resblock reconstruction head.

## Training servers and checkpoints

The user put a read token on each server: "Give the box a token. We have two tokens on different accounts." The user, on the per-GB data prices: "The data cost is for the machine!!!"

| Server | GPU | Location | Rental cost (USD/h) | Data cost (USD/GB) | Runs |
|---|---|---|---|---|---|
| cf-513 (vast 63561833) | RTX 5090 | South Korea | 0.5044 | 0.0052 | the 2 stopped runs, then L_align, horizons 1 to 8, then L_align, horizons 1 to 32, window 4,096 |
| cf-513b (vast 63711520) | RTX 5090 | Taiwan | 0.6513 | 0.0013 | joint loss tau 0.3, horizons 1 to 8, steps 1 to 8,670 |
| cf-513c (vast 63723533) | RTX 5090 | South Korea | 0.5044 | 0.0052 | joint loss tau 0.3, horizons 1 to 8, from its 5k save, then joint loss tau 0.3, horizons 1 to 32, window 4,096 |

S3 files (MD5 matches ETag): `manual/cf_runs/cf-513/<run>/ckpt/` holds each save, and `heads/` holds the resblock head of each save. For the window 1,024 runs, `ckpt/` also holds the optimizer file of each scored save (`results/run3/s3_pair_check_10k.txt`, `results/run3/s3_pair_check_100k.txt`, `results/run4/s3_pair_check_r2_10k.txt`, `results/run4/s3_pair_check_100k.txt`, `results/s3_pair_check_100k.txt`). For the window 4,096 runs, `ckpt/` keeps the 75k and 80k optimizer files (`results/run5/s3_complete_check.txt`, `results/run6/s3_complete_check.txt`), so a later session can resume from 80k.
