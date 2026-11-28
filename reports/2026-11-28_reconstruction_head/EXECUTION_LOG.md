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

The outputs go to `/home/jupyter/cf_runs/cf-486/trial/`.

- Smoke test (GPU 0 of elisa, 15 heads, 200 steps of 256 windows). The peak is
  2.6 GiB reserved. The steady state is about 3 steps/s. In each step, the
  backbone passes (with the copies) take 0.15 s, and the 15 heads take 0.18 s.
- Memory. The GRU of the patch encoder takes 4.81 GiB for 256 windows: a linear
  head of #425 on the encoder alone has this peak. So a step runs passes of 128
  windows (`--pass-rows`). `EXTRA="--pass-rows 64"` halves the memory of a
  pass. The speed probe is another process. It has the memory of a control
  head (4.9 GiB reserved), and `PROBE_STEPS=0` stops it.
- Token. The stream reads the Hub with no token (`TOKEN_FILE=none`, the
  default of `train_trial.sh`). Do not use the token of #482 or the old shared
  token. `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` stops the cached token of the
  machine.
- Scores. A score of a control head took 9 to 16 min on a GPU of elisa
  (11-25 to 11-27). `score_trial.sh` runs one head for each process. A
  rollout that several heads share is not small: it needs a change of the
  main loop of the eval.
- The speed of the control head on its box is 7.85 steps/s for 30k steps (an
  RTX 5090: 15.6 steps/s at step 1,000 and 7.8 from step 3,000). The speed
  probe of `train_trial.sh` gives its speed on the machine of the trial.
- Step 4. `make_jobs.py --backbone <name>=<checkpoint>`, once for each
  backbone, gives the jobs of one process. Each backbone takes 64 MB.
  Rows 6 and 8 of #482 need the code of PR #484. In a merge of this branch
  with it (no conflict), one process trained `block_k3` on tiny backbones of
  rows 4, 6, 7 and 8, and the eval loaded each head.

## The checks of this stage

All on the CPU of elisa.

| Check | Result | Record |
|---|---|---|
| `tests/test_486_residual_block_head.py` | 84 passed | the PR |
| 34 changes of the code that each break one rule of the head, the loss, the trainer, the eval or the scripts | a test fails for each change | `results/mutations_cpu.txt` |
| Existing heads: 21 kinds of head, solo and shared, 4 steps each, and 5 heads under B4 on 2 configs, on `origin/experiments` and on this branch | equal bit for bit | `results/nonregression_cpu.txt` |
| The full test suite on `origin/experiments` and on this branch | 24 failed and 5,522 passed, then the same 24 failed and 5,605 passed | `results/full_suite_failures.txt` |
| The heads learn: 5 heads, 300 steps of 32 windows of the real stream, real backbone | the loss on f^(0) goes from 0.43 (step 1) to 0.180 (block, block_wide), 0.183 (the k3 heads) and 0.185 (linear), mean of the last 100 steps. The control head has 0.175 at these steps, with 256 windows | `cf_runs/cf-486/sanity/` |
| Dry run: `train_trial.sh` (15 heads, 4 steps of 8 windows of the real stream, and the probe), `score_trial.sh` (15 heads, 2 configs), `compile_trial.py` | exit code 0 | `results/dry_run_cpu.txt` |
