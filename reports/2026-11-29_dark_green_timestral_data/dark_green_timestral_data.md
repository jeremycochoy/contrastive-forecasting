# Dark green trained on the Timestral data mix: no clear difference

The run, dark green trained on the Timestral data mix, has a lower GM-MASE and GM-CRPS than both dark green trainings from 75k steps on. The gap is larger than the noise of one training at some stops only, thus the verdict rule of the paper ablations gives no clear difference. The cooldown of the run is below the 2 dark green cooldowns at its 3 stops, and the same rule gives no clear difference.

![GM-MASE and GM-CRPS at each stop](plots/scores.png)

The gap of the run to the mean of the 2 trainings is larger than the noise of one training (the largest gap between the 2 trainings at a stop from 50k on) at these stops (`results/score_table.txt`):

- GM-MASE: 3 of 6 (75k, 100k, 125k)
- GM-CRPS: 4 of 6 (100k, 125k, 150k, 166k)

![GM-Relative MASE per GIFT-Eval domain at each stop](plots/radar_domains.png)

The run is below both trainings on Econ/Fin, Sales and Web/CloudOps at each stop from 25k on, and never below both on Transport (`results/radar_domains.txt`).

![GM-Relative MASE per dataset and per domain at 166k steps](plots/radar_166k.png)

At 166k the run is below both trainings on 11 of 28 datasets (between the 2 trainings on 11, above both on 6), with the largest relative gaps on car_parts, m4_weekly and m4_hourly (`results/radar_166k.txt`).

![GM-Relative MASE of the 3 cooldowns per dataset and per domain at 166k steps](plots/radar_cooldown_166k.png)

At 166k the cooldown of the run is below both dark green cooldowns on 10 of 28 datasets and above both on 14 (`results/radar_cooldown_166k.txt`).

![The weighted parts of the training loss of the run and the 2 dark green trainings](plots/loss_composition.png)

The run ends with a lower total training loss than both dark green trainings, mostly in the alignment term at distances 2 to 4 (`results/loss_parts_binned.tsv`, the bin at step 159077).

![One batch of the loader, real stream with no Hugging Face token](plots/data_check.png)

![The same batch, positions 448 to 576 of each row](plots/data_check_zoom.png)

Some real rows and some crossfade rows of the batch hold only zeros (see "All-0 rows" in the facts of the run).

## The certainty that the run is worse

The certainty that the run is worse is the share of the 100,000 draws in which the gap of the run is positive. Each draw takes the 23 GIFT-Eval datasets (the 6 M4 datasets count as 1 dataset) with replacement (`scripts/certainty.py`, `results/certainty.csv`):

| Comparison | Metric | Gap at 166k | Share of draws worse at 166k | Gap at the best stop | Share of draws worse at the best stop |
|---|---|---|---|---|---|
| The run against the mean of the 2 dark green trainings | GM-MASE | -0.0104 | 1.4 % | -0.0124 | <0.1 % |
| The run against the mean of the 2 dark green trainings | GM-CRPS | -0.0145 | <0.1 % | -0.0030 | 8 % |
| Dark green seed 2 against seed 1 (certainty that seed 2 is worse) | GM-MASE | | 48 % | | 72 % |
| Dark green seed 2 against seed 1 (certainty that seed 2 is worse) | GM-CRPS | | 86 % | | 90 % |

## The two data packages

| | Dark green | The run |
|---|---|---|
| Rows of a step | 254 real + 2 forked ARMA + 3 crossfade = 259 (256 x 0.0078125 = 2, plus 1 triplet of 3 rows) | 80 % real + 10 % composite + 10 % crossfade: 204 + 26 + 26 = 256 (`results/run_record.txt`) |
| The synthetic kind | forked ARMA row: a synthetic ARIMA series, the 2 rows of a pair share a prefix and then diverge (`src/synthetic_forked_arma.py`) | composite row: a synthetic series of a piecewise linear trend, an ARMA part and waves (`src/synthetic_composite.py`) |
| Crossfade rows | 1 triplet of 3 rows, each row a blend of 2 real rows, label 0 | each row a blend of 2 rows from the real and composite rows of the step, label 0 |
| Labels of the synthetic rows | 0 | the frequency and seasonality ids of the generator |
| Flags | `--synth-kind forked-arma --mix-ratio 0.0078125 --crossfade-triplets 1` | `--synth-kind composite --mix-ratio 0.1 --crossfade-ratio 0.1 --crossfade-parents all` ([docs/data_mix_flags.md](../../docs/data_mix_flags.md)) |
| Equal in both | real rows from GiftEvalPretrain, 1,024-value windows, mixup on 30 % of the steps | same (`results/run_record.txt`) |
| The nearest ablation | the paper ablations ran dark green with 256 rows and no crossfade rows: GM-MASE 0.9285 at 166k, no clear difference (`../2026-11-27_paper_ablations/results/ablation_gm_mase.csv`, row `g166b_w320e6f6_ab02_no_crossfade`) | |

## The scores at each stop

GM-MASE at each stop, noise of one training 0.0189 (`results/score_table.txt`):

| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | Gap to their mean | Threshold (mean + noise) | Run against the 2 seeds |
|---|---|---|---|---|---|---|
| 10k | 0.9844 | 0.9863 | 0.9748 | +0.0038 | 0.9995 | between |
| 25k | 0.9580 | 0.9510 | 0.9445 | +0.0103 | 0.9667 | above both |
| 50k | 0.9302 | 0.9325 | 0.9390 | -0.0055 | 0.9547 | below both |
| 75k | 0.9155 | 0.9336 | 0.9396 | -0.0211 | 0.9555 | below both |
| 100k | 0.9185 | 0.9345 | 0.9455 | -0.0215 | 0.9589 | below both |
| 125k | 0.9229 | 0.9412 | 0.9431 | -0.0192 | 0.9611 | below both |
| 150k | 0.9187 | 0.9260 | 0.9450 | -0.0168 | 0.9544 | below both |
| 166k | 0.9197 | 0.9303 | 0.9299 | -0.0104 | 0.9490 | below both |

GM-CRPS at each stop, noise of one training 0.0132 (`results/score_table.txt`):

| Stop | Timestral data | Dark green, seed 1 | Dark green, seed 2 | Gap to their mean | Threshold (mean + noise) | Run against the 2 seeds |
|---|---|---|---|---|---|---|
| 10k | 0.7087 | 0.6936 | 0.6925 | +0.0156 | 0.7063 | above both |
| 25k | 0.6843 | 0.6766 | 0.6716 | +0.0102 | 0.6873 | above both |
| 50k | 0.6643 | 0.6627 | 0.6594 | +0.0032 | 0.6743 | above both |
| 75k | 0.6586 | 0.6591 | 0.6702 | -0.0061 | 0.6779 | below both |
| 100k | 0.6503 | 0.6633 | 0.6700 | -0.0163 | 0.6799 | below both |
| 125k | 0.6536 | 0.6733 | 0.6636 | -0.0148 | 0.6817 | below both |
| 150k | 0.6472 | 0.6575 | 0.6707 | -0.0169 | 0.6773 | below both |
| 166k | 0.6480 | 0.6595 | 0.6656 | -0.0145 | 0.6758 | below both |

The verdict rule of the cooldown gives no clear difference on GM-MASE and on GM-CRPS (`results/score_table.txt`):

- GM-MASE: under the mean minus the noise at 0 of 3 stops, above the mean plus the noise at 0 of 3
- GM-CRPS: under the mean minus the noise at 1 of 3 stops (166k), above the mean plus the noise at 0 of 3

GM-MASE of the cooldowns, noise of one training 0.0189 (`results/score_table.txt`):

| Stop | Timestral data, cooldown | Dark green, cooldown 1 | Dark green, cooldown 2 | Gap to their mean |
|---|---|---|---|---|
| 140k | 0.9174 | 0.9260 | 0.9274 | -0.0093 |
| 150k | 0.9210 | 0.9368 | 0.9315 | -0.0131 |
| 166k | 0.9131 | 0.9296 | 0.9324 | -0.0179 |

GM-CRPS of the cooldowns, noise of one training 0.0132 (`results/score_table.txt`):

| Stop | Timestral data, cooldown | Dark green, cooldown 1 | Dark green, cooldown 2 | Gap to their mean |
|---|---|---|---|---|
| 140k | 0.6535 | 0.6602 | 0.6615 | -0.0073 |
| 150k | 0.6550 | 0.6655 | 0.6637 | -0.0096 |
| 166k | 0.6482 | 0.6636 | 0.6627 | -0.0150 |

## The facts of the run

| Fact | Value |
|---|---|
| The run | dark green (the reference recipe of the [paper ablations](../2026-11-27_paper_ablations/paper_ablations.md)) trained on the [Timestral data mix](#the-two-data-packages), with the label "Timestral data" in the figures and tables |
| Decision rules, fixed before the first score (issue comment 7258098867) | At 75k: continue to 166k. At 166k: make the cooldown. Both decisions apply because both metrics are at or under their thresholds at each stop from 50k on (`results/score_table.txt`) |
| Verdict rule of the paper ablations | a clear difference needs a gap larger than the noise of one training at each stop from 50k on. The gap is between the run and the mean of the 2 dark green trainings. The run must be on the same side of the mean at each stop (`results/score_table.txt`) |
| Verdict rule of the cooldown | the same rule compares the cooldown of the run to the mean of the 2 dark green cooldowns. A clear difference needs a gap larger than the noise at each of the 3 stops, always on the same side of the mean (`results/score_table.txt`) |
| Above both dark green trainings | 4 of 16 scores, all before 75k (`results/score_table.txt`) |
| Seed of the run | 20260520 (`results/run_record.txt`) |
| GM-Relative MASE | the MASE of the model divided by the MASE of the seasonal naive, as a geometric mean over the configurations of a group (1 = seasonal naive, `scripts/radar.py`) |
| Relative gap of a dataset | the GM-Relative MASE of the run divided by the mean of the 2 trainings (`results/radar_166k.txt`) |
| Best stop of a run | the stop with the lowest GM-MASE of the 8 stops. Both metrics use this stop (`scripts/certainty.py`): 75k for the run, 150k for seed 1, 166k for seed 2 (`results/certainty.csv`) |
| What the certainty measures | it gives only the effect of the choice of the datasets. The noise of one training gives the effect of a second training (`scripts/certainty.py`) |
| Parts of the training loss | 10 ℒ_align at distance 1 and at distances 2 to 4 (the distance = the rollout step), SIGReg on e and on h at the weight 1, and 0.1 ℒ_rep (`scripts/loss_composition.py`) |
| Loss comparison | the batches of the run and of the 2 dark green trainings hold different rows. Thus a lower training loss of the run does not show a better forecast |
| All-0 rows | 4.15 % of the real rows and 7.09 % of the crossfade rows in 300 batches hold only zeros (`results/data_check.txt`). The normalizer of the trainer marks each value of such a row as padding (`tests/test_419_gift_pretrain.py`: `assert (out == 0).all() and skip.pad_mask.all()`) |
| Data check before the start | the 2 data-check figures (`plots/data_check.png`, `plots/data_check_zoom.png`) went to the chat at 16:50 UTC and to the issue (comment 7259290250) at 16:56 UTC on 2026-11-29. The training started at 17:09 UTC (`results/run_record.txt`). The user wrote "Data looks good to me." in the chat at 19:36 UTC on 2026-11-30, after the end of the cooldown (`results/run_record_cooldown.txt`). PR comment 7289743746 records it |
| Joint effect | the score difference is the joint effect of all the changes in the data package, and no measurement here separates them |
| Run code | `65d4c937`: the code of dark green seed 2 (`c886f88e`) plus the data mix and the rate decay flags of the cooldown ([EXECUTION_LOG.md](EXECUTION_LOG.md)) |
| Parity of the codes | the reference flags on both codes give equal steps on the CPU: all 35 columns of the loss log are equal at each of 3 steps (`results/parity_cpu.txt`) |
| Equality to Timestral | 5 of 5 batches equal bit for bit against `timestral-reproduction 76e52d6` (`results/timestral_equality.txt`) |
| Score code | `842eb5eb`: the score code of the paper ablations, which accepts an empty Hugging Face token. The box had no token (`results/score_code.txt`) |
| Forecast head | the attention head of the paper ablations, trainer md5 `6d3a59a1` (`results/score_code.txt`) |
| Second head check | A score with the head without attention (8 residual blocks) can give a second check. The user decided on 2026-11-30 not to make this score, for lack of compute |
| Resume rule of the synthetic rows | each training leg (a start, a resume or the cooldown) draws its synthetic rows with the random key [seed + 10000, count of the real rows used so far]. The base run had one start and no resume ([EXECUTION_LOG.md](EXECUTION_LOG.md)) |
| The start of the 3 cooldowns | all 3 cooldowns use the same rate decay flags. The cooldown of the run starts from its own 125k save. The 2 dark green cooldowns start from the 125k save of seed 1 ([EXECUTION_LOG.md](EXECUTION_LOG.md)) |
| The resume of the cooldown: 2 limits that apply only to the cooldown comparison | the cooldown of the run draws new synthetic rows (synthetic seed [20270520, 25500000]), and the stream of the real rows continues at position 25,500,000 (`results/run_record_cooldown.txt`). The dark green cooldowns used the forked ARMA path, which starts again at its first draws ([docs/data_mix_flags.md](../../docs/data_mix_flags.md)). A resume restores the CPU random states of torch and of numpy. A resume does not restore the CUDA random state, thus the mixup permutation (the CUDA generator) does not continue its sequence. The dark green runs have the same limit ([EXECUTION_LOG.md](EXECUTION_LOG.md)) |
| Training | one box (1 x RTX 5090, [EXECUTION_LOG.md](EXECUTION_LOG.md)), 166,000 steps in 17.8 h (`results/run_record.txt`). The cooldown: one start, steps 125,000 to 166,000 in 4.6 h on the same box (`results/run_record_cooldown.txt`) |
| Saves | 36 backbones and the optimizer files of 125k and 166k in `s3://model.artifacts/manual/cf_runs/cf-489/g166b_w320e6f6_timestral_mix/ckpt/`. The cooldown: 9 backbones (130k to 166k) and the 166k optimizer file in `s3://model.artifacts/manual/cf_runs/cf-489/g166b_w320e6f6_timestral_mix_cd125to1em6/ckpt/`. Each 166k pair loads with md5 = ETag, all values finite, step 166000 (`results/s3_saves.txt`, the check of the cooldown pair at 16:13 UTC) |
| The run scripts, the checks, the tests and the box flow | [EXECUTION_LOG.md](EXECUTION_LOG.md). Each figure script is in `scripts/`, with its inputs in its docstring |
