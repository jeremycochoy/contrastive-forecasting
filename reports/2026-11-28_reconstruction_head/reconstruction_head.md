# A residual-block head on one forecast latent has a GM-MASE between the linear head and the transformer control head

On one frozen forecast latent, the residual-block head has lower GM-MASE than the `linear` head and higher GM-MASE than the transformer control head.

![GM-MASE and GM-CRPS of the 5 variations](plots/trial_summary.png)

*The 5 variations after 30,000 steps: 3 head seeds, their mean ± 1 std, and the control head. Strategy B4 on the 97 GIFT-Eval configs, the reference backbone (width 320, 166,000 steps) frozen (`scripts/plot_summary.py`).*

The [selection rule](EXECUTION_LOG.md) selects `block_wide` for its lowest mean GM-MASE, but the gap to the one-seed control head has no standard deviation.

![The MASE of each config against the horizon](plots/trial_mase_by_horizon.png)

*The MASE of each config divided by the MASE of the control head, against the horizon in patches of 16 values (row 2 shows a point outside 0.93 to 1.12 as a triangle at the edge). From `scripts/compile_trial.py`.*

The 1-patch horizon carries 62% of the sum of the log MASE ratios (`block_wide` / control head). Its config `us_births/M/short` carries 43% of the full gap, and `block_wide` still has the higher GM-MASE without this config (`results/horizon_gap.csv`).

![The score ratios of the variations](plots/metric_ratios.png)

*The 16 metric ratios: geometric means over the 3 head seeds and configs, with 95% bootstrap intervals over configs (`results/metric_ratios.csv`, `scripts/metric_ratios.py`, `scripts/plot_summary.py`).*

For `block_wide`, K = 3 lowers GM-CRPS at medium and long horizons, and raises GM-MASE at short horizons and across all 97 configs combined. The GM-CRPS ratio interval across all 97 configs includes 1.

## The compute time of one head

![The compute time of the training of one head](plots/compute_time.png)

*The training of one head: the backbone passes and the steps of the head (`results/speed.json`, head seed 20260722). From `scripts/plot_summary.py`.*

A `block_wide` head takes about 70% of the compute time of the control head (compute time only: no process start and no wait for the data stream). The two times come from different loads of the GPU, so the ratio is approximate.

## Protocol

- The head: the residual block of TimesFM as a decoder. One forecast latent of the frozen backbone gives 9 quantiles of 16 values ([`docs/residual_block_head.md`](../../docs/residual_block_head.md)). A rolled latent f^(j) results from j additional forecaster applications after the direct output f^(0), with each application using the previous output. K counts additional rolled latents in training: K = 3 uses f^(0) through f^(3), and evaluation uses the B4 rollout.
- The backbone: the reference run `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k` (width 320) at 166,000 steps.
- The training: the settings of the control head (`results/control_job.jsonl`): 30,000 steps of 256 windows, AdamW at 1e-3, grad-clip 1.0, the pinball loss, and TF32. The 15 heads (5 variations x 3 head seeds: 20260722 to 20260724) train in one process, with one backbone pass a step. The 3 head seeds change only the head's initial weights: the backbone and the data stream are the same.
- The control head: the 2-layer transformer of 2,512,784 parameters, on the same backbone, with one seed. The gap reflects differences in input (`e_then_f`: encoder latents followed by forecast latents), architecture, size, and dropout (0.1) between the control and the 5 variations.
- The score: `eval_gift_eval_official.py`, strategy B4, 97 GIFT-Eval configs, 64 windows in one pass. B4 reads the context and rolls out one forecast latent for each patch of the horizon. GM-MASE and GM-CRPS are the geometric means over the configs of the metric divided by the metric of Seasonal Naive.
- The selection rule, written before any score ([`EXECUTION_LOG.md`](EXECUTION_LOG.md)): the lowest mean GM-MASE over the 3 head seeds. Mean scores tie when their difference is below the larger standard deviation, with ties favoring fewer parameters and then lower K. The selection and the later checkpoint curves use the same benchmark.
- The commands, each block from a frozen copy of its commit ([`EXECUTION_LOG.md`](EXECUTION_LOG.md) has the copy command and the checks). The training (GPU 0 of elisa, 2026-11-28), at commit 29a4a81f with the no-token `train_trial.sh`:

  ```bash
  GPU=0 bash train_trial.sh    # the 15 heads
  ```

  The speed probe and the scores, at commit b1b983e2:

  ```bash
  GPU=0 bash train_trial.sh    # trains no head again, writes the probe
  GPU=0 bash score_trial.sh    # 97 configs for each head
  ```

  The tables and the figures, at this commit:

  ```bash
  python3 compile_trial.py --out <report folder>
  python3 select_variation.py
  python3 metric_ratios.py
  python3 horizon_gap.py --control <control all_results.csv>
  python3 plot_summary.py
  ```

## Annex: the scores and the times

| Variation | Hidden width | K | Parameters | GM-MASE | GM-CRPS | Training loss |
|---|---|---|---|---|---|---|
| `block` | 320 | 0 | 195,168 | 0.9456 ± 0.0004 | 0.6704 ± 0.0002 | 0.1686 |
| `block_wide` (selected) | 1,280 | 0 | 641,568 | 0.9430 ± 0.0015 | 0.6691 ± 0.0004 | 0.1681 |
| `block_k3` | 320 | 3 | 195,168 | 0.9516 ± 0.0007 | 0.6663 ± 0.0007 | 0.1928 |
| `block_wide_k3` | 1,280 | 3 | 641,568 | 0.9492 ± 0.0023 | 0.6645 ± 0.0018 | 0.1924 |
| `linear` | | 0 | 46,224 | 0.9756 ± < 0.0001 | 0.6921 ± < 0.0001 | 0.1762 |
| control head | | | 2,512,784 | 0.9303 | 0.6595 | |

*Mean ± 1 std over the 3 head seeds (`results/trial_variations.csv`). The training loss is the mean of the last 1,000 steps (with K = 3, the mean over the 4 rolled copies). The loss of the control head is not comparable (dropout and another input), so its cell is empty.*

| Head | Training compute time (s) | Backbone passes (s) | Head updates (s) | Evaluation time (s) |
|---|---|---|---|---|
| `block_wide` | 3,221 | 2,968 | 253 | 764 (mean of 3, two scores at once) |
| control head | 4,512 (30,000 steps at 6.65 steps/s) | not measured | not measured | 660 (RTX 5090, another box, do not compare) |

*From `results/speed.json` (head seed 20260722), `results/step4_cost.csv` and `results/trial_scores.csv`. The control rate is the 500-step probe on the same GPU, under another load.*

The differences and the tie limits of the selection are in `results/selection.txt`.
