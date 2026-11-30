# Execution log: dark green on the data of the Timestral composite run (#489)

This file is the plan of the run and the record of the checks. The report comes after the run.

## The code

| What | Commit | Folder on elisa |
|---|---|---|
| Run code: the code of dark green seed 2 (`c886f88e`) plus the data mix (`1797c11d`, the cherry-pick of `23821ffb` of the PR) plus the rate decay flags of the cooldown (`65d4c937`, the cherry-pick of `3c1e4701`) | `65d4c937eb5ee92df51cc4248fd6bd2da703d160`, branch `run/cf-489-timestral-mix` | `/home/jupyter/cf_runs/cf-489/code_65d4c937` (md5 of the tree `6281eda03f8579f9e69e96183eca4ec0`) |
| Score code: the score code of 13 rows of #482 (`f14b0a5e`) plus the empty token | `842eb5eb21a7a78fe7f1dd9acf12e492c0acf1e3`, branch `run/cf-489-heads` | `/home/jupyter/cf_runs/cf-489/ff_code_842eb5eb` (md5 of the tree `8fc56aa16e811e2377f3e7fad53c6489`) |
| Head trainer: `train_heads_tf32.py`, md5 `6d3a59a1` (unchanged) | #425 | `/home/jupyter/cf_runs/hp64/bench_1123/` |

Dark green seed 1 trained on `038ea26c` and seed 2 on `c886f88e`. The cooldowns of dark green trained on `3c1e4701`.

## The runs

| Run | What | Steps | Stops with a score |
|---|---|---|---|
| `g166b_w320e6f6_timestral_mix` | dark green on the mix, seed 20260520 | 0 to 166k | 10, 25, 50, 75, 100, 125, 150, 166k |
| `g166b_w320e6f6_timestral_mix_cd125to1em6` | the cooldown: rate 1e-3 x 0.5^((step - 125000) / 4114) | 125k to 166k | 140, 150, 166k |

`scripts/make_runs.py` writes the two run folders (`/home/jupyter/cf_runs/cf-489/box_train/`). Each run script is the dark green script with only these data flags changed, plus its name, its paths and its header:

| Dark green | This run |
|---|---|
| `--synth-kind forked-arma` | `--synth-kind composite` |
| `--mix-ratio 0.0078125` | `--mix-ratio 0.1` |
| `--crossfade-triplets 1` | `--crossfade-ratio 0.1 --crossfade-parents all` |

A step of dark green has 254 real rows, 2 forked ARMA rows and 3 crossfade rows (259). A step of this run has 204 real rows, 26 composite rows and 26 crossfade rows (256). `docs/data_mix_flags.md` describes the mix.

## The decisions

- Labels: the composite rows have the frequency and seasonality ids of the generator. The crossfade rows have the id 0. Timestral has no label, thus the labels have no equality check.
- Resume: the synthetic rows of a leg draw from `[seed + 10000, position]`, as the stream draws from `[seed, position]`. The position is the count of the real rows that the run consumed. Thus a resume and the cooldown draw new rows. The other paths keep their fixed seed.
- Time: the synthetic rows of a batch take about 23 ms on the CPU. A thread makes the batches, and the trainer waits 0.3 ms (`results/time_of_a_batch.txt`).
- Hugging Face: no token. Each code folder has an empty `hf_token.txt`. `run_wave.sh` and `head_eval_bb.sh` now refuse only a missing token file. That is the one change of the score code (`results/score_code.txt`).
- HTTP 429 of Hugging Face: a range read tries 20 times, with waits up to 300 s (about 1 hour), and the stream then tries a failed chunk 3 times more. The supervisor starts the trainer up to 20 times. The follower gives each stop 3 tries of its head and of its score, and one more at the end.
- An error in the thread that makes the batches stops the trainer with an error, and the supervisor starts it again (tests).
- The rows of 0: an all-0 real row holds only 0 values of the data. On the box, 4,031 of the 98,548 cut windows are all 0, and 116 of them are also padded. Thus the padding is not the cause (Runner round 1, PR comment 7259636829 of 2026-11-29 17:22). A blend with such a parent is all 0 too, by the rule of #421, as in Timestral (`tests/test_489_composite_mix.py`). `results/data_check.txt` gives their shares. The trainer masks such a row: the normaliser marks each of its values as padding (`test_an_all_zero_series_stays_zero_without_nan` of `tests/test_419_gift_pretrain.py`), and each loss term equals the one with the padding removed (`tests/test_419_padding_losses.py`).
- The final save: the run script and the supervisor end when a 166k file exists, as those of dark green. They do not load it. The scripts stay equal to the reference. The run counts as ended only after the 166k backbone and its optimizer file load from S3 (the orchestrator checks this).
- The package age rule: `setup_base_box.sh` installs only pinned versions. The youngest is 41 days old (`results/package_ages.txt`).
- The decision rule: `score_table.py` prints the verdict of the rule of issue comment 7258098867 at 75k and at 166k. No script stops a run.

## The checks of this stage

| Check | Result | Record |
|---|---|---|
| Parity: the reference flags on `code_c886f88e` and on `code_65d4c937`, CPU, batch 128, 3 steps | equal: 35 columns at each step, and equal to `parity_cpu.txt` of #482 | `results/parity_cpu.txt` |
| The run script of the training on the run code, CPU, batch 128, 3 steps | exit code 0, 102 real + 13 composite + 13 crossfade rows, no NaN | `results/mix_cpu.txt` |
| The batches of the mix against Timestral `76e52d6`, seed 20260520, batch 256, window 1,024, the same corpus | 5 of 5 batches equal bit for bit (204 real, 26 composite and 26 crossfade rows), on the run code and on the PR | `results/timestral_equality.txt` |
| The tests of the mix of the PR (`tests/test_489_composite_mix.py`), and the 6 test files of its paths, on the run code | 48 and 151 passed | `results/tests_run_code.txt` |
| The older data paths against the code of before | 25 of 25 equal bit for bit, on the PR and on the run code | `results/old_paths.txt` |
| The cooldown script on the run code, from a save at 125k with its optimizer file (`--resume`), CPU, batch 16, 3 steps | exit code 0. It resumes at 125,000, with new positions of the stream and of the synthetic rows, and the rate is 1e-3 x 0.5^(3 / 4114) after 3 steps | `results/cooldown_cpu.txt` |
| 300 batches of the real stream with no token, on the run code | the first batch after 37 s (615 range reads), then 16 batches per s, no failed read. 4.2 % of the real rows and 7.1 % of the crossfade rows are all 0 | `results/data_check.txt`, `plots/data_check.png`, `plots/data_check_zoom.png` |
| The score code against `ff_code_f14b0a5e` | 2 scripts, `DEPLOYED_COMMIT` and the token file differ | `results/score_code.txt` |
| The S3 copies from end to end, with the options of the run | 6 of 6 steps pass (a new box with only the newest pair keeps the optimizer file of 125k), S3 clean at the end | `results/box_copy_s3_check.txt` |
| The full test suite of the PR, CPU | 5,929 passed, 3 skipped, 4 failed, and the same 4 fail on the base | `results/tests_full_suite.txt` |

## The flow of one box

The tools are in `scripts/`, and `start_box.sh`, `pull_box.sh`, `s3_box_copy.py` and `hb_check.sh` of #482 with their options. `deploy_tools.sh` puts all of them in `/home/jupyter/cf_runs/cf-489/tools/`. The box keeps the layout `/workspace/hp64` of #425.

1. `rent_box.sh` of #425 (1 x RTX 5090).
2. `setup_box.sh`: the packages, gift-eval, the GIFT-Eval data, the run code, the run folder, the follower, the TF32 head trainer and the score code, with an md5 check of each. No token reaches the box. Its last step writes `/workspace/hp64/setup_done_<run>`.
3. `start_run.sh`: the supervisor, the follower, then `pull_box.sh` on elisa.
4. `pull_box.sh`, every 10 min: the scores, the eval folders, the losses CSV and the logs to elisa, and from the box to `s3://model.artifacts/manual/cf_runs/cf-489/<run>/ckpt/`: the backbone of each save, the optimizer file of the newest stop, and always the one of 125k.
5. `CF=/home/jupyter/cf_runs/cf-489 bash hb_check.sh`: the health check of the boxes of `boxes.tsv`.

```bash
BOX=root@<ip> BOX_PORT=<port> CODE=code_65d4c937 HEAD_CODE=ff_code_842eb5eb RUN=<run> bash setup_box.sh
BOX=root@<ip> BOX_PORT=<port> RUN=<run> SHORT=<short> LABEL=<label> ID=<vast id> bash start_run.sh
```

A resume on a new box: the steps of #482 (`EXECUTION_LOG.md`, "Resume on a new box"), with `s3_box_copy.py seed <run> <box> <port> --card cf-489` and the tools of this card.

### The cooldown

The orchestrator decides at 166k. On the box of the training (after its last head and its last score) or on a new box:

1. `setup_box.sh` with `RUN=g166b_w320e6f6_timestral_mix_cd125to1em6`.
2. `s3_box_copy.py init g166b_w320e6f6_timestral_mix <box> <port> --card cf-489 --step 125 --to-run g166b_w320e6f6_timestral_mix_cd125to1em6`.
3. `start_run.sh` with the run name of the cooldown.

## The figures

`score_table.py` writes `results/scores.csv` and prints the tables. `plot_scores.py` draws `plots/scores.png`: GM-MASE and GM-CRPS at each stop, against the two dark green trainings, with the cooldowns. `data_check.py` draws a batch of the loader at 2 scales (`plots/data_check.png`, `plots/data_check_zoom.png`).

## The run

`g166b_w320e6f6_timestral_mix` trained on box 63198114 (`cf-489-tsmix`, 1 x RTX 5090, machine 143669, Puerto Rico, 0.6867 USD/h, download 0 USD/GB).

| What | Value |
|---|---|
| Start | 2026-11-29 17:09:56 UTC, start 1 of 20 of the supervisor |
| End | 2026-11-30 10:55:26 UTC, code 0: 166,000 steps in 17.8 h, with one start |
| Scores | 8 of 8 stops, `WAVE_END rc=0` at each stop. The last one at 2026-11-30 11:24:55 UTC |
| Hub and values | 0 HTTP 401, 403 or 429, 0 retries and 0 NaN in `train.log` |
| 75k decision | continue to 166k (PR comment 7267470024) |
| 166k decision | make the cooldown (PR comment 7277018286) |
| Final save | the 166k backbone and its optimizer file load from S3: md5 = ETag, all values finite, step 166000 (the orchestrator, 2026-11-30 11:05 UTC). The 125k pair, the start of the cooldown, passes the same check |
| S3 | 36 backbones and the optimizer files of 125k and 166k in `ckpt/`. The logs in `logs/` (18 objects) |

The two decisions use the rule of issue comment 7258098867. `results/score_table.txt` gives the verdicts. The records: `results/run_record.txt`, `results/s3_saves.txt`, `results/per_config/` and `results/train_losses_every_500.csv`.

The cooldown started on the same box at 2026-11-30 11:30:25 UTC (PR comment 7277907295). The next section gives its record.

## The cooldown

`g166b_w320e6f6_timestral_mix_cd125to1em6` trained on the box of the run (63198114), after the 166k score of the run.

| What | Value |
|---|---|
| Start | 2026-11-30 11:30:25 UTC, start 1 of 20 of the supervisor |
| Resume | the 125k save of the run with its optimizer state, at step 125,000. The stream and the synthetic rows continue at position 25,500,000 (125,000 x 204 real rows) |
| Rate | 1e-3 x 0.5^((step - 125000) / 4114), thus 1.0e-6 at 166k. The 130k optimizer file holds 4.30665e-4, the value of the formula |
| End | 2026-11-30 16:06:02 UTC, code 0: steps 125,000 to 166,000 in 4.6 h, with one start |
| Scores | 3 of 3 stops (140k, 150k, 166k), `WAVE_END rc=0` at each stop. The last one at 2026-11-30 16:35:33 UTC |
| Hub and values | 0 HTTP 401, 403 or 429, 0 retries of a chunk and 0 NaN in `train.log`. One range read failed one time, and its second try passed |
| Final save | the 166k backbone and its optimizer file load from S3: md5 = ETag, all values finite, step 166000 (the orchestrator, 2026-11-30 16:13 UTC) |
| S3 | 9 backbones (130k to 166k) and the optimizer file of 166k in `ckpt/`. The logs in `logs/` (13 objects) |

The records: `results/run_record_cooldown.txt`, `results/s3_saves.txt`, `results/per_config/` and `results/train_losses_every_500_cooldown.csv`.

## Facts for the report

- Seed 1 of dark green used the stream module of PR #480 from 35k to 45k (#482). This run uses the module of `038ea26c`, as seed 2.
- A resume restores the CPU random states of torch and of numpy. A resume does not restore the CUDA random state. The mixup permutation comes from the CUDA generator, thus a resume does not continue its sequence. The dark green runs have the same limit. State it in the report if the run resumes, and for the cooldown.
- The PR code carries the same mix lines as the run code (`23821ffb` and its cherry-pick `1797c11d`). The run trains `65d4c937`. The PR code has the later merges of `experiments` too.
- The labels of the composite rows come with the series: the forked ARMA rows of dark green have the id 0. Thus the difference of the scores is the joint effect of the data package.
