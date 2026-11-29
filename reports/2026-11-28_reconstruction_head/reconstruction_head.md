# A residual-block head on one forecast latent comes close to the transformer control head

A small residual-block head on one frozen forecast latent comes close to the transformer control head and does not reach it: GM-MASE 0.9430 against 0.9303. The backbone is the reference at 166k steps, and the score is on the 97 GIFT-Eval configs with strategy B4.

![GM-MASE and GM-CRPS of the 5 variations](plots/trial_summary.png)

*The 5 variations after 30,000 steps on the frozen backbone: 3 head seeds, their mean ± 1 std, and the control head. K counts the rolled copies of the latent in the training. From `scripts/plot_summary.py`.*

The rule of [`EXECUTION_LOG.md`](EXECUTION_LOG.md) selects `block_wide` (hidden width 1,280): the lowest mean GM-MASE over the 3 head seeds, with no tie. The 3 head seeds move the init of the head only (the backbone and the data stream are the same), so the gap to the one-seed control head gets no std. Over the 97 configs, the GM-MASE ratio `block` / `block_wide` is 1.0028 (95% interval 1.0009 to 1.0048), so the selection holds.

![MASE against the horizon](plots/trial_mase_by_horizon.png)

*The MASE of each config divided by the MASE of the control head, against the horizon in patches of 16 values (the number of configs in parentheses). From `scripts/compile_trial.py`.*

The two metrics do not agree on K = 3: `block_wide_k3` is better in GM-CRPS at medium and long horizons, and worse in GM-MASE at short horizons.

| Ratio | Metric | Configs | Value | 95% interval |
|---|---|---|---|---|
| `block_wide_k3` / `block_wide` | GM-CRPS | all 97 | 0.9931 | 0.9860 to 1.0003 |
| `block_wide_k3` / `block_wide` | GM-CRPS | 21 medium | 0.9791 | 0.9702 to 0.9873 |
| `block_wide_k3` / `block_wide` | GM-CRPS | 21 long | 0.9846 | 0.9749 to 0.9934 |
| `block_wide_k3` / `block_wide` | GM-MASE | all 97 | 1.0065 | 1.0012 to 1.0126 |
| `block_wide_k3` / `block_wide` | GM-MASE | 55 short | 1.0121 | 1.0032 to 1.0218 |
| `block` / `block_wide` | GM-MASE | all 97 | 1.0028 | 1.0009 to 1.0048 |

*The geometric mean over the configs of the per-config ratio (3 head seeds), with a bootstrap interval over the configs. A value below 1 favors the first variation. From `scripts/metric_ratios.py` (`results/metric_ratios.csv`).*

## The compute time of one head

A `block_wide` head takes 1.4 times less compute time than the control head, and the frozen backbone pass is the larger part of it. The times come from a loaded GPU, and the control time comes from a 500-step probe under another load, so they are not exact.

| Head | Training, compute time (s) | Backbone passes (s) | Own steps (s) | Score of one head (s) |
|---|---|---|---|---|
| `block_wide` | 3,221 | 2,968 | 253 | 764 (mean of 3, two scores at once) |
| control head | 4,512 (30,000 steps at 6.65 steps/s) | | | |

*From `results/speed.json` (head seed 20260722) and `results/step4_cost.csv`. The score time of the control head is from another machine, so it is not here.*

## Protocol

- The head: the residual block of TimesFM as a decoder. One forecast latent of the frozen backbone gives 9 quantiles of 16 values ([`docs/residual_block_head.md`](../../docs/residual_block_head.md)). The K = 3 training uses the copies of the forecaster in place of the encoder prefix, not the B4 rollout.
- The training: 30,000 steps of 256 windows, AdamW at 1e-3, the pinball loss, TF32 on, the settings of the control head (`results/control_job.jsonl`). The 15 heads (5 variations x 3 head seeds: 20260722 to 20260724) train in one process, with one backbone pass a step.
- The control head: the 2-layer transformer of 2,512,784 parameters, on the same backbone, with the same settings.
- The score: `eval_gift_eval_official.py`, strategy B4, 97 GIFT-Eval configs, 64 windows in one pass. GM-MASE and GM-CRPS are the geometric means over the configs of the metric divided by the metric of Seasonal Naive.
- The selection rule, written before any score ([`EXECUTION_LOG.md`](EXECUTION_LOG.md)): the lowest mean GM-MASE over the 3 head seeds. A tie is a difference smaller than the larger of the two stds, then the fewest parameters win, then the lower K. The selection and the later checkpoint curves use the same benchmark.
- The code: the training at commit 29a4a81f, the speed probe and the scores at b1b983e2 (GPU 0 of elisa, 2026-11-28). The commands, from a frozen copy of the commit ([`EXECUTION_LOG.md`](EXECUTION_LOG.md) has the copy command and the checks):

```bash
GPU=1 bash train_trial.sh    # the 15 heads, then the speed probe of the control head
GPU=1 bash score_trial.sh    # 97 configs for each head
python3 compile_trial.py --out <report folder>
python3 select_variation.py
```

## Annex: the scores of the variations

| Variation | Hidden | K | Parameters | GM-MASE | GM-CRPS | Training loss |
|---|---|---|---|---|---|---|
| `block` | 320 | 0 | 195,168 | 0.9456 ± 0.0004 | 0.6704 ± 0.0002 | 0.1686 |
| `block_wide` (selected) | 1,280 | 0 | 641,568 | 0.9430 ± 0.0015 | 0.6691 ± 0.0004 | 0.1681 |
| `block_k3` | 320 | 3 | 195,168 | 0.9516 ± 0.0007 | 0.6663 ± 0.0007 | 0.1928 |
| `block_wide_k3` | 1,280 | 3 | 641,568 | 0.9492 ± 0.0023 | 0.6645 ± 0.0018 | 0.1924 |
| `linear` (the floor) | | 0 | 46,224 | 0.9756 ± 0.0000 | 0.6921 ± 0.0000 | 0.1762 |
| control head | | | 2,512,784 | 0.9303 | 0.6595 | 0.1653 |

*Mean ± std over the 3 head seeds (`results/trial_variations.csv`). The training loss is the mean of the last 1,000 steps. With K = 3 it is the mean over the 4 copies (on f^(0) only: 0.1700 and 0.1696).*

| Candidate | Mean GM-MASE | Std | Difference to the lowest | Tie limit | Tie |
|---|---|---|---|---|---|
| `block` | 0.9456 | 0.0004 | 0.0027 | 0.0015 | no |
| `block_wide` | 0.9430 | 0.0015 | 0 | 0.0015 | the lowest |
| `block_k3` | 0.9516 | 0.0007 | 0.0087 | 0.0015 | no |
| `block_wide_k3` | 0.9492 | 0.0023 | 0.0062 | 0.0023 | no |

*The selection (`results/selection.txt`, from `scripts/select_variation.py`). The tie limit is the larger of the two stds.*
