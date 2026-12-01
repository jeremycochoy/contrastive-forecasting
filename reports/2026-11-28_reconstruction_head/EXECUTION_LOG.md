# Execution log: the reconstruction head (#486)

This file is the plan of the trial and the record of the checks. The report
file comes later.

## The code

| Part | Where |
|---|---|
| The head, and B4 with it | `src/forecasting_head.py` (`ResidualBlockQuantileHead`) |
| The frozen latents, the rolled copies and the loss | `src/latent_head.py` |
| The flags, the solo run and the speed record | `train_forecasting_head.py` |
| One backbone pass for several heads | `train_forecasting_heads_shared.py` |
| The head off its keys, and the wall time | `eval_gift_eval_official.py` |
| The flags in full | `docs/residual_block_head.md` |

## The trial

The backbone is the reference at 166k (SHA-256 8a81d82a25ba7a88...). Each
setting is that of its control head (`results/control_job.jsonl`): 30,000 steps
of 256 windows, the stream of seed 20260722, AdamW at 1e-3, the pinball loss,
TF32 on. A test compares the flags.

| Name | Head | Parameters | Training latents |
|---|---|---|---|
| block | hidden 320 | 195,168 | f^(0) |
| block_wide | hidden 1280 | 641,568 | f^(0) |
| block_k3 | hidden 320 | 195,168 | f^(0) to f^(3) |
| block_wide_k3 | hidden 1280 | 641,568 | f^(0) to f^(3) |
| linear | one matrix | 46,224 | f^(0) |

Each variation has 3 head seeds: 20260722, 20260723 and 20260724. The 15 heads
train in one process, on the same batches and one backbone pass a step. The
file of a head holds its seed: `qhead_<tag>_s<seed>_final.pth`.

`--grad-clip 1.0` stays in the jobs, although `CLAUDE.md` says to use no
grad-clip. It is the setting of the control head, and the trial compares the
heads with the control head.

The control head (2,512,784 parameters, `head-causal` transformer, 2 layers)
has GM-Relative MASE 0.9303, GM-Relative CRPS 0.6595 and a training loss of
0.1653 (mean of the last 1,000 steps). `compile_trial.py` gives these three
values from its files.

## Selection rule

Selection rule (written on 2026-11-28, before any score). The candidates are the non-linear heads: block, block_wide, block_k3, block_wide_k3. `linear` is the floor and is not selected. For each variation, the score is the mean GM-Relative MASE over the 3 head seeds (97 configs, B4). The lowest mean wins. Two variations tie when the difference of their means is smaller than the larger of their two standard deviations over the seeds. Among tied variations, take the one with the fewest parameters, then the lower K. GM-Relative CRPS is reported and does not select. The GIFT-Eval scores select the variation, so the report states that the selection and the final curves use the same benchmark.

The tie, written by the orchestrator on 2026-11-28 at 21:39 UTC, before any
score: each variation ties with the variation of the lowest mean, and the
larger of their two standard deviations is the limit.

`trial_variations.csv` gives the mean (`gm_mase`) and the sample standard
deviation (`gm_mase_std`) of each variation.

## The run of the trial

| Step | Result |
|---|---|
| Training of the 15 heads (code 29a4a81f, GPU 0 of elisa) | rc=0, 2026-11-28, 20:14 to 23:10 UTC. 10,564 s for the 15 heads in one process |
| Speed probe (code b1b983e2, `probe_sync/`) | rc=0. The control head has 6.65 compute steps/s |
| Scores (code b1b983e2, 97 configs, 64 windows in one pass) | 15 heads, `SCORE_END rc=0`. The first head ran alone for its first 267 s (about 20 of its 97 configs), to measure the memory. Then the other 14 heads ran, 2 at once, and the first head ran with the second until its end |
| GPU memory of the scores | 1,898 to 1,904 MiB for each process, and at most 3,808 MiB for the two (the limit is 5,500 MiB). The first score had 1,902 MiB before the second started |
| `compile_trial.py` and `select_variation.py` | exit code 0 |

Three notes:

- The eval times (`eval_seconds`, `results/eval_times.txt`) depend on the load of
  GPU 0 (other processes used it) and on the two scores at once. Do not compare
  them with the control head.
- The time of a head in `results/score_trial.out` can include the wait for a slot
  of `score_trial.sh`. The time of the eval is in `results/eval_times.txt`.
- `code_29a4a81f_notoken` is the code of the training. `src/` and the eval
  scripts are equal in this copy and in `code_b1b983e2`.

### The selected variation

The numbers come from `results/trial_variations.csv`, and
`scripts/select_variation.py` applies the rule (`results/selection.txt`).

| Variation | Parameters | K | GM-MASE, mean of 3 seeds | Std | Difference to the lowest | Limit | Tie |
|---|---|---|---|---|---|---|---|
| block | 195,168 | 0 | 0.9456 | 0.0004 | 0.0027 | 0.0015 | no |
| block_wide | 641,568 | 0 | 0.9430 | 0.0015 | 0 | 0.0015 | yes |
| block_k3 | 195,168 | 3 | 0.9516 | 0.0007 | 0.0087 | 0.0015 | no |
| block_wide_k3 | 641,568 | 3 | 0.9492 | 0.0023 | 0.0062 | 0.0023 | no |

The std is the spread over 3 head seeds, which move the init of the head only.
The backbone and the data stream are the same for each head. The GIFT-Eval
scores select the variation, so the final curves of step 4 use the same benchmark.

The lowest mean is block_wide, and no other candidate ties with it. The selected
variation is **block_wide** (641,568 parameters, K = 0). Its GM-MASE is 0.9430
and its GM-CRPS is 0.6691. The control head has 0.9303 and 0.6595. The floor
`linear` has 0.9756 and 0.6921.

## Step 4: cost

- Count. Step 4 has 152 checkpoints: 19 runs x 8 stops. The runs are the reference, its second training `ab00`, and the 17 ablations `ab01` to `ab17` of #482. The stops are 10k, 25k, 50k, 75k, 100k, 125k, 150k and 166k steps. At 01:13 UTC on 2026-11-29, the S3 record of #482 has no checkpoint of `ab00` and `ab17` at 125k, 150k and 166k.
- One checkpoint (`block_wide`, K = 0, 1 head seed, `results/step4_cost.csv` by `scripts/step4_cost.py`). The training takes 3,221 s: 2,968 s of backbone passes and 253 s of the steps of the head. The score takes 764 s (mean of the 3 `block_wide` scores, 2 at once). In step 4, each checkpoint has its own backbone, so heads of different checkpoints share no pass.
- 152 checkpoints. The training takes 136.0 GPU-hours. The scores take 16.1 GPU-hours with 2 at once (as in the trial), and 32.3 with one score at a time. The total is 152.1 GPU-hours with 2 scores at once, and 168.3 with one score at a time.
- 3 head seeds in one process. The heads share the pass, so for each checkpoint the training adds 2 x 253 s, and the score adds 2 x 764 s. The total is 205.7 GPU-hours with 2 scores at once, and 254.1 with one score at a time.
- Conditions. The numbers hold for a loaded RTX 4090 (GPU 0 of elisa, 2026-11-28 and 2026-11-29). The training part is compute time only: the start of a process and the wait for the stream are not in it. The control probe (one process, one head, 500 steps) took 104.8 s of wall time for 75.2 s of compute time (`results/speed.json`). A start is a larger part of 500 steps than of 30,000, so the probe can overstate this excess. The 136.0 GPU-hours are a lower estimate of the occupied GPU time. The control head ran at 7.85 steps/s on a RTX 5090 of #425, against 6.65 steps/s in the speed probe on the loaded RTX 4090. The trial itself ran at 3.1 steps/s, and at 2.5 steps/s when more processes used GPU 0.
- Not measured. A free RTX 4090: 7.85 and 6.65 come from two GPUs, and 7.85 is a wall-clock rate with the waits for the stream, while 6.65 is a compute rate. A process with one head: its start and its wait for the stream are not in the 3,221 s. A score alone. A backbone other than the reference at 166k. The totals and the 3-seed line are products of the measured times and the counts.

## Step 4: order of the checkpoints

- The trial has one backbone, so it gives no data on the order of the checkpoints.
- Control scores exist at 130 of the 136 stops of the 17 ablations and at the 8 stops of the reference (checked on 2026-11-29 in `reports/2026-11-27_paper_ablations/results/ablation_gm_mase.csv` of the branch `feature/contrastive-forecasting-482`). The missing 6 are `ab16` at 150k and 166k, and `ab17` at 100k, 125k, 150k and 166k.
- After the approval of the user, step 4 starts with the 8 stops of the reference, before the other runs. This first part compares the order of the checkpoints by the new head with the order by the control head (GM-MASE). It takes about 8 GPU-hours (1 head seed).
- This part ran with the head of the search, on both reference trainings: `plots/step4_reference_curves.png` and `results/step4_agreement.csv` (section "Step 4").

## The search after the trial

The user ordered a search of the head on 2026-11-29, with full autonomy, and set the target: "Let's try to reach almost same perf as the tef head" (the attention head). The rounds and their code are in `scripts/run_search.sh` and `scripts/make_jobs.py`. Each round is one process on one stream, so the losses of its heads are paired. The seeds are the head seeds 20260722 to 20260724.

- Round 1: 1, 2 and 4 residual blocks. Each block adds to the latent, with no norm, LayerNorm or the sphere. Also 1 block of width 5,120.
- Round 2: 8 blocks, 8 blocks of width 640, 4 blocks of width 2,560, dropout 0.1.
- Round 3: 4 blocks with LayerNorm (seeds 2 and 3), the final LayerNorm, 8 blocks of width 640, and the cosine rate with a warm-up. The rate is 1e-3 or 5e-4.
- Round 4: 4 blocks with LayerNorm and 1 or 3 rolled latents. The weight of the rolled latents is 50% (1 rolled latent), 75% (3) or 25% (3).
- Round 5: 4 and 8 blocks with LayerNorm, rate 5e-4, warm-up and cosine, with and without dropout 0.1, 3 seeds.
- Round 6: SwiGLU in the 4-block head, widths 1,280 and 848, 3 seeds, no dropout.
- Round 7: the 8-block and the 4-block head of round 5 with 3 rolled latents at a weight of 25%, 3 seeds.

### Rule for the head of step 4

Written on 2026-11-29 at 22:00 UTC, before any 3-seed score of rounds 5 to 7.

The candidates are the heads with 3 seeds in rounds 5 to 7, and the 4-block and 8-block heads of round 3 with their 3 seeds. For each candidate, take the mean over the seeds of GM-MASE and of GM-CRPS (97 configs, strategy B4). The attention head has GM-MASE 0.9303 and GM-CRPS 0.6595.

- A candidate is eligible when its mean GM-MASE is at most 0.9303 + 0.0017 and its mean GM-CRPS is at most 0.6595 + 0.0012. The two margins are the standard deviations of the one-seed scores of the 4-block head in round 3, so a difference inside them is noise.
- Among the eligible heads, take the lowest sum of GM-MASE / 0.9303 and GM-CRPS / 0.6595. If two sums differ by less than 0.0005, take the head with fewer parameters.
- If no head is eligible, take the lowest sum and say so.

The selection uses the same GIFT-Eval benchmark as step 4, so the report states it.

**Note, 2026-11-30.** The rule names "the 4-block and 8-block heads of round 3 with their 3 seeds", but `b8_w1280_layer` (round 2) and `b8_w640_layer` (round 3) have 1 seed each. On that seed, their GM-MASE (0.9357 and 0.9401) is above the limit 0.9320, so they are not eligible. Each 8-block head with 1 seed has a sum of 1.9982 or more, against 1.9868 for the selected head. The ExperimentReviewer recomputed the rule from `results/search_scores.csv` (PR #487, 13:04 UTC). The selected head does not change: `b8_w1280_layer_k3_c25_lr5_warm1000_cosine`.

### Search artefacts

Written on 2026-11-30 on the CPU, from the 7 folders of the search. Run from the report folder:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=/home/jupyter/cf_runs/cf-486
S="$B/search $B/search2 $B/search3 $B/search4 $B/search5 $B/search6 $B/search7"
python3 scripts/compile_search.py --out . $S  # results/search_scores.csv
python3 scripts/collect_search.py --out . $S  # results/search_losses.csv, search_per_config.csv
cp $B/bench_precision/pass.json results/pass_precision.json
python3 scripts/plot_search_scores.py         # plots/search_scores.png
python3 scripts/plot_search_losses.py         # plots/search_loss_curves.png
python3 scripts/plot_loss_vs_score.py         # plots/loss_vs_score.png
```

- `search_scores.csv` has 45 heads (27 variations) and the attention head. Each has the 97 configs.
- `src/gift_scores.py` gives each GM value of `search_scores.csv` again from `search_per_config.csv` and `paper/data/gift_eval/seasonal_naive.csv` (largest difference 2.2e-16). The mean of the last 10 rows of `search_losses.csv` is `train_loss` (largest difference 2.1e-7).
- `pass_precision.json`: for each precision of the frozen backbone pass, and passes of 128 or 256 rows, the median time of one step of 256 windows (`ms`), the time of the GRU patch encoder in it (`gru_ms`), the peak memory (`peak_gib`), and the cosine and the relative difference of the latents f against fp32 + TF32 with 128 rows. The windows are random walks with a season, not the stream.
- The search uses `--pass-dtype fp16`: the GRU, the attention, the FFN and the convolution in fp16, and the residual stream in fp32. No line of `pass_precision.json` has this exact policy.
- The script of `pass_precision.json` is not in the repository, because it reads the frozen copy `code_b1b983e2` and the jobs file of the trial, and it needs a GPU. It is `/home/jupyter/cf_runs/cf-486/bench_precision/bench_pass.py`, with its log `bench_pass.log` (2026-11-29).

## Step 4

The approval of the user, in the chat:

- 2026-11-29, 21:33 UTC: "Once you found the right head that equal or beat both gm mase and crps, you can start rescoring the two dark green on it. Then the ablation."
- 2026-11-30, 09:39 UTC: "Yep, then you can add to the report self review etc."
- 09:40 UTC: "You can also rescore tau 0.3 please :)" and "so actually 3 full runs :D"
- 11:47 UTC: "You know what I allow you to rent a machine, to move faster. And then you can start rescoring the ablation ones where the result is uncertain, like No L_Rep, or No DropKey, etc."

The head and the code:

- The head: `b8_w1280_layer_k3_c25_lr5_warm1000_cosine`, head seed 20260722, 30,000 steps of 256 windows. Its flags: `--head-arch resblock --head-hidden-dim 1280 --head-blocks 8 --head-norm layer --head-rollout-depth 3 --head-copy-share 0.25 --lr 5e-4 --warmup-steps 1000 --schedule cosine --pass-dtype fp16 --head-seed 20260722`. The other flags are those of the attention head (`make_jobs.py`).
- The code: the frozen copy `/home/jupyter/cf_runs/cf-486/code_bad16d85` (commit bad16d85). `scripts/run_step4.sh` of the branch is the same file. After bad16d85, the branch changes 2 trainer files only (the speed record and a refusal). The implementation review of 83306a27 found that these changes move no value of a head.
- One process trains the heads of 2 stops of one run on one stream. Then it scores each head on the 97 configs (B4). Each GPU of elisa runs 2 processes. The command for one stop:

```bash
cd /home/jupyter/cf_runs/cf-486/code_bad16d85/reports/2026-11-28_reconstruction_head/scripts
CODE=/home/jupyter/cf_runs/cf-486/code_bad16d85 STEP4=/home/jupyter/cf_runs/cf-486/step4b SCORE_JOBS=2 \
  VARIATION=b8_w1280_layer_k3_c25_lr5_warm1000_cosine GPU=0 bash run_step4.sh g166b_w320e6f6_ab00_ref_seed2 166
```

The runs:

- Done: the two reference trainings, 8 of 8 stops each. Seed 1 (`g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k`) ran from 05:20 to 11:12 UTC on 2026-11-30. Seed 2 (`g166b_w320e6f6_ab00_ref_seed2`) ran from 09:59 to 17:24 UTC.
- Running at 20:37 UTC: tau 0.3 and the 17 ablations on the box (`box/launch_box.sh`), and the stops 75k and 166k of `ab04`, `ab08`, `ab10` and `ab15` on elisa (`step4b/queue_extra.sh`). The box skips a stop that has an elisa score when its piece starts. A later PR adds these scores.
- At 21:21 UTC, the box stopped the 3 data ablations (`ab01_no_synth`, `ab02_no_crossfade`, `ab03_no_mixup`) on the order of the user: "Ignore the data ablation we know data it's useful". They get no step-4 score.
- The files on elisa, in `/home/jupyter/cf_runs/cf-486/step4b/<run>/`: `heads/<tag>/` (the head `qhead_<tag>_final.pth`, its losses, `gift/all_results.csv`), `results/score_<tag>.txt` (GM-MASE, 4 decimals) and `logs/` (`train_<stops>.log`, the jobs `train_<stops>.jsonl`, `score_<tag>.log`). The tag is `<run>_bb<k>k_h30k_<head>_s20260722`.
- The box: on the order of the user, the orchestrator rented a box with 8 RTX 5090 GPUs, and it ran step 4 from 12:18 UTC. It stopped at vast credit 0 at about 18:20 UTC with no score, because the head trainer has no resume (its files: `/home/jupyter/cf_runs/cf-486/box/`). After the top-up of the user, `box/restart_box.sh` started it again at 19:34 UTC, and each stop trains again from step 0.

The artefacts, on the CPU, from the report folder:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nice -n 19 python3 scripts/collect_step4.py --out . /home/jupyter/cf_runs/cf-486/step4b
nice -n 19 python3 scripts/plot_step4.py
nice -n 19 python3 scripts/step4_noise.py
nice -n 19 python3 scripts/step4_agreement.py
nice -n 19 python3 scripts/plot_step4_gaps.py
```

- `collect_step4.py` writes `results/step4_scores.csv` and `results/step4_per_config/<run>.csv`. It stops when a GM-MASE does not round to its score file. At 18:55 UTC: 16 stops of 2 runs. The per-config files and `paper/data/gift_eval/seasonal_naive.csv` give each GM value again (largest difference 5e-7, the rounding to 6 decimals). At 166k, seed 1 has the 97 values of the search head with the same head seed, bit for bit (`search_per_config.csv`).
- `plot_step4.py` draws `plots/step4_reference_curves.png`. When tau 0.3 or an ablation has a score, it also draws `plots/step4_ablation_gm_mase_steps.png` and `plots/step4_ablation_gm_crps_steps.png`. A test with stand-in rows (the attention-head scores of #482) drew the 18 panels.
- `step4_noise.py` writes `results/step4_noise.csv` with the function `noise()` of #482. For the attention head, it gives the values of #482 again (0.0189 and 0.0132), or it stops.
- `step4_agreement.py` compares the two heads on the checkpoints that both scored. `results/step4_agreement.csv` gives the Spearman correlation of the checkpoints between the two heads, over all the stops and from 50k on. `results/step4_head_gaps.csv` gives the gap at each checkpoint (new head minus attention head). It flags a gap above the noise of one training, the smaller noise of the two heads in `step4_noise.csv`.
- At 19:15 UTC, on the 16 stops of the 2 references: Spearman 0.86 (GM-MASE) and 0.82 (GM-CRPS), and 0.71 and 0.64 from 50k on. 4 of 16 GM-MASE gaps and 1 of 16 GM-CRPS gaps are above the noise (0.0186 and 0.0105). All 5 are at 10k or 25k, and the new head is worse at each.
- `plot_step4_gaps.py` (round 7 of the report review) draws `plots/step4_head_gaps.png` from `results/step4_head_gaps.csv`: the gap at each checkpoint, with a band of ± the smaller noise of the two heads.
- When tau 0.3 or an ablation has the scores of both heads, `step4_agreement.py` adds the lines "all runs". A test with stand-in rows (the attention-head scores of `ab01` and `ab14` of #482, plus 0.01 or 0.02) gave these lines. The lines of the references did not change.
- To add the later scores, run the same 5 commands. Give each step-4 folder to `collect_step4.py`.

### The box run, 2026-11-30 to 2026-12-01

The box trained and scored tau 0.3 and the 14 ablations: 112 stops. elisa did the stops 75k and 166k of `ab04`, `ab08`, `ab10` and `ab15` (`step4b/queue_extra.sh`): 8 stops. The scripts of the box are in `/home/jupyter/cf_runs/cf-486/box/`.

- `ab17_no_sigreg` at 150k and 166k: the two heads completed their training in the first box run, before the stop at credit 0. After the restart, the trainer skipped them, because their final heads existed. Then the piece scored them (19:53 UTC). Same code, same seed.
- At 22:44 UTC (`box/rebalance_box.sh`) and at 05:39 UTC on 2026-12-01 (`box/rebalance2_box.sh`), the orchestrator moved stops that had not started to other GPUs of the box. Only the grouping of the stops in processes changed: same code, same seed, same steps.
- In the night, the Hub answered 429 (Too Many Requests) to the box streams in short episodes. The stream (`src/gift_pretrain.py`) tries a chunk 20 times over about 58 minutes. It recovered each time, and no training failed. `results/step4_skips.csv` gives the 429 lines of each training.
- `box/final_copy_box.sh` copied the step-4 folder of the box to `/home/jupyter/cf_runs/cf-486/step4box/`, and it checked the MD5 of its 1,651 files (`box/md5_box.txt`). Then the orchestrator destroyed the box (2026-12-01, 09:02 UTC, after 21 h 4 min, $142.00). The logs of the box are in `step4box/logs/`: one `.out` for each piece, `gpu<N>.out`, `rebalance.out` and `rebalance2.out`.
- The head weights of the box are on S3, not on elisa: `s3://model.artifacts/manual/cf_runs/cf-486/<run>/heads/<tag>/`. `box/upload_manifest.tsv` gives the size and the MD5 of each file, and `box/s3_verify.py` checked each file. The upload has 360 files (12.1 GB):
  - the final and the best weights of the 112 box heads
  - the best weights of the 24 heads of the 3 stopped data ablations
  - 112 optimizer states: the best and the final states of 44 box heads, and the best states of the 24 heads of the data ablations.
- `run_step4.sh` and its box copy `run_step4_box.sh` deleted the optimizer states of 92 heads at the end of their pieces: the 24 heads of elisa and 68 heads of the box. From 06:37 UTC, `box/keep_optimizers_box.sh` kept the others. The disk cleanup of elisa by the orchestrator (`search/clean_snapshots.sh`, now retired) deleted the optimizer states and the best weights of the search heads. In PR #510, commit 7f645231 makes `run_step4.sh` keep the optimizer states. The user: "Optimiser state are important".
- The trainer skips a batch with a NaN or Inf loss, and it logs the skip. Each of the 8 heads of `ab04_instnorm` skipped the batches of the same 83 steps of 30,000, on elisa and on the box. The last skip is at step 29,982. On elisa, the count was 18 at step 7,220. The 8 attention heads of `ab04` in #482 logged 0 skips (`/home/jupyter/cf_runs/cf-482/ff/results_box_ab04/waves/`). No other step-4 training has a skip.

### The source of each stop

- `step4box/<run>/results/` also holds copies of the 8 elisa score files of `step4b` (`step4b/sync_extra_scores.sh`), so that the box skipped these stops. These stops have no head folder in `step4box`. The 8 copies have the MD5 of the elisa files.
- The rule: a stop takes its score file and its eval table from the one folder that has its head folder `<run>/heads/<tag>/`. Thus a stop with a head folder in `step4box` takes its files from `step4box`, and a stop with no head folder in `step4box` takes them from `step4b`. Each stop has exactly one source.
- `collect_step4.py` applies the rule. It stops with an error when two folders have the head folder of one stop, when no folder has it, or when a copy does not have the bytes of the score file of its source. Two tests with temporary folders check this in `tests/test_486_residual_block_head.py`. Both tests fail on the script before the rule.
- `step4box` also has the folders of the 3 stopped data ablations, with head folders and no score file. They give no line.

### The artefacts of tau 0.3 and the 14 ablations

Written on 2026-12-01 on the CPU of elisa, from the report folder:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=/home/jupyter/cf_runs/cf-486
nice -n 19 python3 scripts/collect_step4.py --out . $B/step4b $B/step4box
nice -n 19 python3 scripts/plot_step4.py
nice -n 19 python3 scripts/step4_noise.py
nice -n 19 python3 scripts/step4_verdicts.py
nice -n 19 python3 scripts/step4_agreement.py
nice -n 19 python3 scripts/step4_skips.py $B/step4b $B/step4box
```

- `collect_step4.py`: 136 stops of 17 runs, 8 stops each. `step4b` is the source of 24 stops: the 2 references, and 75k and 166k of `ab04`, `ab08`, `ab10` and `ab15`. `step4box` is the source of the other 112. The 16 lines of the references did not change. The per-config files give each GM value again (largest difference 5e-7).
- `plot_step4.py` draws `plots/step4_ablation_gm_mase_steps.png` and `plots/step4_ablation_gm_crps_steps.png`, 15 panels each. It draws `plots/step4_reference_curves.png` again, with the same bytes. `step4_noise.py` gives the same `results/step4_noise.csv`.
- `step4_verdicts.py` writes `results/step4_verdicts.csv`: the verdict of each run with the selected head. It uses the rule and the functions of `verdict_table.py` of #482, with the noise of the selected head (0.0186 GM-MASE, 0.0105 GM-CRPS). The column `verdict_attention_head` is the verdict of #482. tau 0.3 is not a row of #482, so the script applies the same rule to its 8 stops in `gm_crps.csv` of #482. The same code gives the 28 ablation lines of `verdict_table.csv` of #482 again, cell for cell.
- `step4_agreement.py` now adds one line for each run to `results/step4_agreement.csv`, between the lines of the two references and the lines of all runs. The 4 lines of the references did not change.
- `step4_skips.py` writes `results/step4_skips.csv`: one line for each train log (41 logs). The logs of each run train each of its scored stops once.
- Verdicts: the two heads give the same verdict in 25 of 30 cases (15 runs, 2 metrics). The selected head differs for `ab04` (GM-MASE: no clear difference, GM-CRPS: better, against worse for both), `ab13` (worse for both metrics, against no clear difference) and `ab11` (GM-CRPS: no clear difference, against worse).
- Agreement: over the 136 checkpoints, the Spearman correlation of the two heads is 0.74 (GM-MASE) and 0.75 (GM-CRPS). From 50k on (102 checkpoints), it is 0.65 and 0.66.
- The full test file `tests/test_486_residual_block_head.py` (with `GIFT_EVAL`, on the CPU): 155 passed.

### The margins, the skipped steps and the fp32 check of `ab04`

Round 8: the gaps of the ExperimentReviewer (PR #510, comment 7306574553) and the answer of the Fable expert (comment 7306854603). Written on 2026-12-01 on the CPU of elisa, from the report folder:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=/home/jupyter/cf_runs/cf-486
nice -n 19 python3 scripts/step4_verdicts.py                      # adds the margins
nice -n 19 python3 scripts/step4_skips.py $B/step4b $B/step4box   # adds step4_skip_steps.csv
nice -n 19 python3 scripts/check_step4_fp32.py $B/step4b $B/step4box  # a check, no output file
# after the fp32 scores (about 19:00 UTC), by the orchestrator:
nice -n 19 python3 scripts/step4_fp32.py $B/step4_fp32            # results/step4_fp32.csv
```

- Margins. `step4_verdicts.csv` has 2 new columns: `margin` (the selected head) and `margin_attention_head`. A margin is the signed distance of the deciding gap to the noise: the larger of (smallest gap - noise) and (-noise - largest gap). It is positive for "worse" and "better", and negative for "no clear difference". The script uses the unrounded gaps, so `ab04` GM-CRPS has +0.0011 (0.00105). The 4-decimal gaps of the file give 0.0010. The other columns did not change.
- The same verdict in 25 of 30 cases. The margins of the 5 different verdicts (selected head / attention head): `ab04` GM-MASE -0.0151 / +0.0680, `ab04` GM-CRPS +0.0011 / +0.0305, `ab11` GM-CRPS -0.0012 / +0.0021, `ab13` GM-MASE +0.0083 / -0.0163, `ab13` GM-CRPS +0.0104 / -0.0064. Each of the 25 same verdicts has a margin of 0.0035 or more with both heads.
- Skipped steps. `step4_skip_steps.csv` has one line for each head with skips: the 8 heads of `ab04`. All 8 heads skip the same 83 steps, from step 92 to step 29,982, on elisa (75k and 166k) and on the box (the other 6 stops). `step4_skips.csv` has the same bytes.
- `plot_search_losses.py`. Commit 221ce3fb added the group `_fp32` to the pattern of the names, and the label function did not read it (4 tests failed). The label now adds "fp32 pass". No head of the search has `_fp32`, so the plots do not change.

The fp32 check of `ab04` (option c of the Fable expert):

- Reason. Each of the 8 fp16 heads of `ab04` skipped the batches of the same 83 steps (NaN or Inf loss). The GM-CRPS verdict "better" of `ab04`, the only "better" of the 14 ablations, passes the threshold by 0.0010 only (0.00105). The attention head of #482 gives "worse", and its 8 heads of `ab04` had 0 skips.
- The run. The orchestrator trains the 8 heads of `ab04` again on a fp32 pass: the variation `b8_w1280_layer_k3_c25_lr5_warm1000_cosine_fp32` (commit 221ce3fb), with the same head seed, steps and stream. The code is `/home/jupyter/cf_runs/cf-486/code_bad16d85_fp32`. The folder is `/home/jupyter/cf_runs/cf-486/step4_fp32`, with the layout of `step4b`. In `run_fp32.sh`, GPU 0 trains 10k to 75k and GPU 1 trains 100k to 166k, from 09:36 UTC. The scores come at about 19:00 UTC.
- At 09:52 UTC, the fp32 heads are at step 1,000 (GPU 1) and 1,500 (GPU 0), with 0 skips. The fp16 heads had 3 skips before step 1,000 (steps 92, 295 and 527).
- `step4_fp32.py` writes `results/step4_fp32.csv`, one line for each metric and stop of `ab04`: the fp16 and the fp32 score, the difference fp32 minus fp16, the head-seed noise, the skipped batches of each head, and the verdict and margin of the run with each head. The head-seed noise is the standard deviation of the scores of the 3 head seeds of the selected head (`search_scores.csv`): 0.0013 GM-MASE and 0.0006 GM-CRPS. The verdict uses the rule of #482 with the two fp16 references and their noise (0.0186 and 0.0105).
- `check_step4_fp32.py` runs `step4_fp32.py` in a temporary folder, on the 8 fp16 heads of `ab04` under the fp32 name (score files, eval tables, train logs):
  - The copy: differences of 0, 83 skips for each head, and the verdicts and margins of `step4_verdicts.csv`.
  - The CRPS of each config x 1.003 and no skip line: GM-CRPS +0.0019 to +0.0022, above the head-seed noise at 8 of 8 stops, the verdict "no clear difference" (-0.0009), 0 skips.
- With no 166k score, `step4_fp32.py` stops. With `--allow-missing`, it writes 14 lines with the verdict "partial". On the real folder before the first fp32 score (read only), it stops with "no fp32 score".
- `tests/test_486_residual_block_head.py` has 6 new tests: the margin, the skipped steps and the fp32 check. A change of each of 6 parts of the new code makes a test fail. The full file (with `GIFT_EVAL`, on the CPU): 161 passed.

### The yardstick of the fp32 check and the missing stops

Round 9: the gaps of the ExperimentReviewer (PR #510, comment 7307555182) and the decision of the orchestrator. Written on 2026-12-01 on the CPU of elisa, from the report folder:

```bash
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=/home/jupyter/cf_runs/cf-486
nice -n 19 python3 scripts/check_step4_fp32.py $B/step4b $B/step4box  # 3 checks, no output file
# after the fp32 scores, by the orchestrator (no change):
nice -n 19 python3 scripts/step4_fp32.py $B/step4_fp32            # results/step4_fp32.csv
```

- The yardstick of fp32 minus fp16 (the decision of the orchestrator) is the head-seed noise of the selected head itself. It is the standard deviation of its 3 head seeds in `results/search_scores.csv`, the "±" of the Annex of the report: 0.001290 GM-MASE and 0.000554 GM-CRPS (0.0013 and 0.0006).
- The 0.0012 GM-CRPS of the expert answer is not the yardstick. It is a margin of the selection rule: the head-seed noise of the 4-block head `b4_w1280_layer` (0.0017 GM-MASE, 0.0012 GM-CRPS).
- `step4_fp32.py` computes the noise from `search_scores.csv`, with no fixed number. `step4_fp32.csv` gives it with 6 decimals. The new column `head_seed_noise_source` gives the file, the head and its 3 seeds. `above_noise` compares the unrounded values.
- Missing stops (`--allow-missing`). The new column `fp32_missing_stops` names the stops with no fp32 score. When one of them is at 50k or later, `verdict_fp32` is "partial" with no margin. This is the rule of #482 for a row with no 166k score: no effect stated. A missing 10k or 25k stop is not in the rule, so the verdict stays.
- `check_step4_fp32.py` has a check 3: a second copy of the 8 fp16 heads, with no 75k score. It gives 14 lines, the fp32 verdict "partial" with no margin, and "75k" in `fp32_missing_stops`. With the script of 2b8f6b6b, the same input gives GM-CRPS "better (+0.0011)", and the CSV does not show the missing stop. Checks 1 and 2 give the values of round 8.
- `tests/test_486_residual_block_head.py` has 4 new tests: a missing 75k or 10k score, the noise of the selected head only, and the noise of the real `search_scores.csv`. A change of each of 8 parts of the new code makes a test fail, for example the noise of the 4-block head, a fixed 0.0012, or no "partial". The full file (with `GIFT_EVAL`, on the CPU): 165 passed.
- The fp32 run (read only). At 10:08 UTC, the fp32 heads are at step 3,000 (GPU 0) and 2,500 (GPU 1), with 0 skips. At these steps, the fp16 heads had 7 and 6 skips.

### The stop of the fp32 check

- At 12:22 UTC, the orchestrator stopped the fp32 run on the order of the user. No fp32 head finished, and no fp32 score exists. The `ab04` rows keep the fp16 scores and verdicts.
- At the stop, the fp32 heads were at step 13,500 (GPU 0) and 12,000 (GPU 1), with 0 skips. At these steps, the fp16 heads had 36 and 32 skips (`results/step4_skip_steps.csv`). The train logs stay in `/home/jupyter/cf_runs/cf-486/step4_fp32/g166b_w320e6f6_ab04_instnorm/logs`.
- The orchestrator removed `step4_fp32.py`, `check_step4_fp32.py` and their tests, and the name part `_fp32` of commit 221ce3fb (`make_jobs.py`, `plot_search_losses.py` and its test). The full test file (with `GIFT_EVAL`, on the CPU): 157 passed.

## How to run it

Use a frozen copy of the reviewed commit, because the eval processes read the
code when they start.

```bash
SHA=<reviewed commit>; CODE=/home/jupyter/cf_runs/cf-486/code_${SHA:0:8}; mkdir "$CODE"
git -C /tmp/contrastive-forecasting-486 archive "$SHA" src experiments/2026-04-13_gift-eval \
  paper/data/gift_eval reports/2026-08-08_rollout_depth/scripts \
  reports/2026-08-08_rollout_depth/results/config_costs.csv \
  reports/2026-10-10_frequency_family_head/scripts reports/2026-11-28_reconstruction_head | tar -x -C "$CODE"
cd "$CODE/reports/2026-11-28_reconstruction_head/scripts"
GPU=1 bash train_trial.sh     # 15 heads, then the speed probe of the control head
GPU=1 bash score_trial.sh     # 97 configs, SCORE_JOBS=2 heads at once
python3 compile_trial.py --out /tmp/contrastive-forecasting-486/reports/2026-11-28_reconstruction_head
```

Then run two scripts from the report folder of the branch. `select_variation.py`
writes the selection in `results/selection.txt`. `collect_results.py` copies the
small files of the trial to `results/`. `--mem-samples` gives it the samples of
the GPU memory.

The outputs go to `/home/jupyter/cf_runs/cf-486/trial/`.

The 15 heads of the trial started on 2026-11-28 at 20:14 UTC. Their code is
`code_29a4a81f_notoken`: commit 29a4a81f, with a `train_trial.sh` that reads
the Hub with no token. The changes after this commit move no value of a head or
of a score. Two parts must come from the reviewed commit:

1. The speed probe of the control head. The clock of 29a4a81f does not wait for
   the GPU in a control head, so its speed can be too high. After `TRAIN_END`,
   start `GPU=0 bash train_trial.sh` of the reviewed commit (GPU 0 has the
   heads). It trains no head again and writes a new probe in `probe_sync/`. No
   script reads the probe of 29a4a81f (`probe/`). Other processes use this GPU
   too, so the speeds of the heads and of the probe depend on their load.
2. `compile_trial.py`. It stops, with the names, when one of the 15 heads is
   not complete: a file is missing, or its configs are not the 97 configs of
   the control head. It also stops with no probe in `probe_sync/`.

- Smoke test (GPU 0 of elisa, 15 heads, 200 steps of 256 windows). The peak is
  2.6 GiB reserved. The steady state is about 3 steps/s. In each step, the
  backbone passes (with the copies) take 0.15 s, and the 15 heads take 0.18 s.
  The trial itself has 2.80 GiB reserved. It has 3.1 steps/s at step 2,500, and
  2.5 at step 5,000 with more processes on the GPU.
- Memory. The GRU of the patch encoder takes 4.81 GiB for 256 windows: a linear
  head of #425 on the encoder alone has this peak. So a step runs passes of 128
  windows (`--pass-rows`). `EXTRA="--pass-rows 64"` halves the memory of a
  pass. The speed probe is another process. It has the memory of a control
  head (4.9 GiB reserved), and `PROBE_STEPS=0` stops it.
- Token. The stream reads the Hub with no token (`TOKEN_FILE=none`, the
  default of `train_trial.sh`). Do not use the token of #482 or the old shared
  token. `train_trial.sh` removes the token variables, and
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` stops the cached token of the machine. A
  test with a stub trainer reads the headers of the stream. The running trial
  has empty variables, so its requests hold an empty token. The Hub accepts
  them.
- Scores. A score of a control head took 9 to 16 min on a GPU of elisa
  (11-25 to 11-27). `score_trial.sh` runs one head for each process. A
  rollout that several heads share is not small: it needs a change of the
  main loop of the eval.
- The speed of the control head on its box is 7.85 steps/s for 30k steps (an
  RTX 5090: 15.6 steps/s at step 1,000 and 7.8 from step 3,000). The speed
  probe of `train_trial.sh` gives its speed on the machine of the trial.
- Do not compare the eval time of the control head with those of the trial. It
  is from another machine, and the trial scores two heads at once.
- Step 4. `make_jobs.py --backbone <name>=<checkpoint>`, once for each
  backbone, gives the jobs of one process. Each backbone takes 64 MB.
  Rows 6 and 8 of #482 need the code of PR #484. In a merge of this branch
  with it (no conflict), one process trained `block_k3` on tiny backbones of
  rows 4, 6, 7 and 8, and the eval loaded each head.

## The checks of this stage

All on the CPU of elisa.

| Check | Result | Record |
|---|---|---|
| `tests/test_486_residual_block_head.py` (with `GIFT_EVAL`) | 101 passed | the PR |
| The other tests of the shared trainer: `test_425_encoder_reconstruction.py`, `test_425_linear_head.py`, `test_freq_family.py`, `test_head_block_sizes.py` | 467 passed | the PR |
| 56 changes of the code that each break one rule of the head, the loss, the trainer, the eval or the scripts (34, and 22 in fix round 2) | a test fails for each change | `results/mutations_cpu.txt` |
| Copy j of the K = 3 training against step j of the B4 rollout, on the trial backbone and GIFT-Eval contexts | copy 0 is step 0. Copies 1, 2 and 3 differ by 9%, 14% and 17% of the norm of the step (mean of 271 pairs). The cosine is 0.996, 0.990 and 0.984 | `cf_runs/cf-486/checks/copy_difference.txt` and `.py` |
| Existing heads: 21 kinds of head, solo and shared, 4 steps each, and 5 heads under B4 on 2 configs, on `origin/experiments` and on this branch | equal bit for bit | `results/nonregression_cpu.txt` |
| The full test suite on `origin/experiments` and on this branch, then at b1b983e2 (after fix round 2), at 03232c1e (after the report) and at 516dcd55 (after the merge of PR #488) | 24 failed and 5,522 passed, then the same 24 failed and 5,605 passed, then the same 24 failed and 5,622 passed at the two commits before #488. At 516dcd55, from a full checkout with a stub token file: 5,655 passed, 4 skipped, 0 failed. PR #488 corrected 19 of the 24 (they compare old loss files, and #477 changed the last digits of the `u_*` columns), and 5 need the full checkout and a token file | `results/full_suite_failures.txt` |
| The heads learn: 5 heads, 300 steps of 32 windows of the real stream, real backbone | the loss on f^(0) goes from 0.43 (step 1) to 0.180 (block, block_wide), 0.183 (the k3 heads) and 0.185 (linear), mean of the last 100 steps. The control head has 0.175 at these steps, with 256 windows | `cf_runs/cf-486/sanity/` |
| Dry run: `train_trial.sh` (15 heads, 4 steps of 8 windows of the real stream, and the probe), `score_trial.sh` (15 heads, 2 configs), `compile_trial.py` | exit code 0 | `results/dry_run_cpu.txt` |
| Dry run of fix round 2, from a frozen copy of 1d4553e2, with a local corpus in place of the Hub | `train_trial.sh` and `score_trial.sh`: exit code 0. A second start trains no head. `compile_trial.py` stops with the 15 names, and passes with `--configs 2` | `results/dry_run_cpu.txt` |
