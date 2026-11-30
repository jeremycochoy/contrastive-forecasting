# Dark green on the data of the Timestral composite run: no clear difference

One dark green training (the reference recipe of the [paper ablations](../2026-11-27_paper_ablations/paper_ablations.md), seed 20260520) trained on the data of the Timestral composite run. From 50k steps on its GM-MASE is below both dark green trainings, and its GM-CRPS from 75k on. With the verdict rule of the paper ablations, both metrics give no clear difference. The gap to their mean is beyond the noise of one training (the largest gap between the 2 trainings from 50k on: 0.0189 GM-MASE, 0.0132 GM-CRPS) at 3 of 6 stops (GM-MASE) and 4 of 6 (GM-CRPS).

![GM-MASE and GM-CRPS at each stop: the run (blue), the two dark green trainings, their cooldowns, and the band of the noise of one training](plots/scores.png)

The certainty that the run is worse, from 100,000 draws of the 23 GIFT-Eval datasets with replacement (`scripts/certainty.py`, `results/certainty.csv`):

| Metric | Run at 166k | Gap to the mean of the 2 trainings | Certainty worse at 166k | Best checkpoint (lowest GM-MASE) | Run at its best | Gap (each run at its own best) | Certainty worse at the best |
|---|---|---|---|---|---|---|---|
| GM-MASE | 0.9197 | -0.0104 | 1.4 % | 75k | 0.9155 | -0.0124 | <0.1 % |
| GM-CRPS | 0.6480 | -0.0145 | <0.1 % | 75k | 0.6586 | -0.0030 | 8 % |
| Seed 2 against seed 1, same recipe | | | GM-MASE 48 %, GM-CRPS 86 % | | | | GM-MASE 72 %, GM-CRPS 90 % |

The draws give the effect of the choice of the datasets, and the noise of one training gives the effect of a second training.

![GM-Relative MASE per GIFT-Eval domain at each stop: the run against the two trainings, ring = seasonal naive](plots/radar_domains.png)

At 166k the run is below both trainings in 5 of the 7 domains, with the largest gaps on Econ/Fin, Web/CloudOps and Sales (`results/radar_166k.txt`).

![GM-Relative MASE per dataset and per domain at 166k steps](plots/radar_166k.png)

![The weighted parts of the training loss of the run and the two dark green trainings](plots/loss_composition.png)

![One batch of the loader from the real stream with no token: 204 real, 26 composite and 26 crossfade rows of 1,024 values](plots/data_check.png)

![The same batch at the values 448 to 576](plots/data_check_zoom.png)

An all-0 real row holds only 0 values of the data (4.15 % of the real rows and 7.09 % of the crossfade rows in 300 batches, `results/data_check.txt`), and the normaliser of the trainer marks each of its values as padding.

## The two data packages

| | Dark green | This run |
|---|---|---|
| Rows of a step | 254 real + 2 forked ARMA + 3 crossfade = 259 | 204 real + 26 composite + 26 crossfade = 256 |
| Labels of the synthetic rows | 0 | the frequency and seasonality ids of the generator |
| Crossfade rows | 1 triplet (3 rows), each row a blend of 2 real rows, label 0 | each row a blend of 2 rows of the real and the composite rows, label 0 |
| Flags | `--synth-kind forked-arma --mix-ratio 0.0078125 --crossfade-triplets 1` | `--synth-kind composite --mix-ratio 0.1 --crossfade-ratio 0.1 --crossfade-parents all` ([docs/data_mix_flags.md](../../docs/data_mix_flags.md)) |
| Trend slope std of a composite row | | 0.003 ([docs/data_mix_flags.md](../../docs/data_mix_flags.md)) |
| Equal in both | real rows from GiftEvalPretrain, 1,024-value windows, mixup on 30 % of the steps | same (`results/run_record.txt`) |
| The nearest ablation | the paper ablations ran dark green with 256 rows and no crossfade rows: GM-MASE 0.9285 at 166k, no clear difference | |

The difference of the scores is the joint effect of this data package, and no measurement here separates its components.

## The scores at each stop

GM-MASE, noise of one training 0.0189 (`results/score_table.txt`):

| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | Gap to their mean | Threshold (mean + noise) | Side of the 2 seeds |
|---|---|---|---|---|---|---|
| 10k | 0.9844 | 0.9863 | 0.9748 | +0.0038 | 0.9995 | between |
| 25k | 0.9580 | 0.9510 | 0.9445 | +0.0103 | 0.9667 | above both |
| 50k | 0.9302 | 0.9325 | 0.9390 | -0.0055 | 0.9547 | below both |
| 75k | 0.9155 | 0.9336 | 0.9396 | -0.0211 | 0.9555 | below both |
| 100k | 0.9185 | 0.9345 | 0.9455 | -0.0215 | 0.9589 | below both |
| 125k | 0.9229 | 0.9412 | 0.9431 | -0.0192 | 0.9611 | below both |
| 150k | 0.9187 | 0.9260 | 0.9450 | -0.0168 | 0.9544 | below both |
| 166k | 0.9197 | 0.9303 | 0.9299 | -0.0104 | 0.9490 | below both |

GM-CRPS, noise of one training 0.0132:

| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | Gap to their mean | Threshold (mean + noise) | Side of the 2 seeds |
|---|---|---|---|---|---|---|
| 10k | 0.7087 | 0.6936 | 0.6925 | +0.0156 | 0.7063 | above both |
| 25k | 0.6843 | 0.6766 | 0.6716 | +0.0102 | 0.6873 | above both |
| 50k | 0.6643 | 0.6627 | 0.6594 | +0.0032 | 0.6743 | above both |
| 75k | 0.6586 | 0.6591 | 0.6702 | -0.0061 | 0.6779 | below both |
| 100k | 0.6503 | 0.6633 | 0.6700 | -0.0163 | 0.6799 | below both |
| 125k | 0.6536 | 0.6733 | 0.6636 | -0.0148 | 0.6817 | below both |
| 150k | 0.6472 | 0.6575 | 0.6707 | -0.0169 | 0.6773 | below both |
| 166k | 0.6480 | 0.6595 | 0.6656 | -0.0145 | 0.6758 | below both |

The cooldowns of dark green, each from the 125k save of seed 1:

| Stop | Cooldown 1 GM-MASE | Cooldown 2 GM-MASE | Cooldown 1 GM-CRPS | Cooldown 2 GM-CRPS |
|---|---|---|---|---|
| 140k | 0.9260 | 0.9274 | 0.6602 | 0.6615 |
| 150k | 0.9368 | 0.9315 | 0.6655 | 0.6637 |
| 166k | 0.9296 | 0.9324 | 0.6636 | 0.6627 |

## The facts of the run

| Fact | Value |
|---|---|
| Decision rules, fixed before any score (issue comment 7258098867 of the card) | at 75k: continue to 166k. At 166k: make the cooldown. Both metrics at or under their thresholds at each stop from 50k on (`results/score_table.txt`) |
| Literal reading of the card | 4 of 16 scores are above both dark green seeds (all the stops, with no margin) |
| Trainings | one training (seed 20260520) against the two dark green trainings |
| Run code | `65d4c937`: the code of dark green seed 2 (`c886f88e`) plus the data mix and the rate decay flags of the cooldown |
| Parity of the codes | the reference flags on both codes give equal steps on the CPU, 35 columns at each of 3 steps (`results/parity_cpu.txt`) |
| Equality to Timestral | 5 of 5 batches equal bit for bit against `timestral-reproduction 76e52d6` (`results/timestral_equality.txt`) |
| Score code | `842eb5eb`: the score code of the paper ablations with the empty token accepted, no token on the box (`results/score_code.txt`) |
| Forecast head | the attention head of the paper ablations: transformer, 2 causal layers, 8 heads, 30k steps, trainer md5 `6d3a59a1` |
| Second head check | a score with the head without attention (8 residual blocks) was not made, for lack of compute (the user, 2026-11-30) |
| Resume rule of the synthetic rows | a leg draws from [seed + 10000, position of the real rows]. The base run had one start and no resume |
| Training | one box (1 x RTX 5090), 166,000 steps in 17.8 h, 0 NaN and 0 lines of HTTP 401, 403 or 429 in the trainer log (`results/run_record.txt`) |
| Tests | 5,929 passed, 3 skipped, 4 failed, and the same 4 fail on the base (`results/tests_full_suite.txt`) |
| Saves | 36 backbones and the optimizer files of 125k and 166k in S3. The 166k pair loads with md5 = ETag, all values finite, step 166000 (`results/s3_saves.txt`) |
| The run scripts, the checks and the box flow | [EXECUTION_LOG.md](EXECUTION_LOG.md). Each figure script is in `scripts/`, with its inputs in its docstring |
