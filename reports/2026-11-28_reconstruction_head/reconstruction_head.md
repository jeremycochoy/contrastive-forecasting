# From 50,000 backbone steps on, a head of 8 residual blocks and the attention head differ by less than the training noise

The search scores 27 variations and selects a head of 8 residual blocks (the selection rule is in the Protocol). From 50,000 backbone steps on, the gap between the two heads stays inside the smaller of their two training noises, on both reference trainings. The training noise of a head is the largest absolute difference of a score between the two trainings at the same stop, from 50k on.

![The two reference trainings scored with each head](plots/step4_reference_curves.png)

*GM-MASE and GM-CRPS of the two reference trainings of the backbone (seed 1 and seed 2), 8 stops each, with the selected head and with the attention head (`results/step4_scores.csv`, `reports/2026-11-27_paper_ablations/results/gm_crps.csv`, `scripts/plot_step4.py`).*

From 50k on, the selected head has a higher GM-MASE on 9 of the 12 checkpoints and a lower GM-CRPS on 8 of 12. From 50k on, the two heads rank the 12 checkpoints with a Spearman correlation of 0.71 (GM-MASE) and 0.64 (GM-CRPS). The selection and the curves above use the same 97 GIFT-Eval configs.

![The scores of the 45 heads of the search](plots/search_scores.png)

*GM-MASE and GM-CRPS of the 45 heads after 30,000 steps (`results/search_scores.csv`, `scripts/plot_search_scores.py`).*

A rolled latent is the output of the forecaster applied again to its own output, and f^(0) is the direct output. At the search checkpoint (166,000 steps of seed 1), the selected head is inside the GM-MASE margin of the selection rule and has a lower GM-CRPS than the attention head.

![The training losses of the main heads of the search](plots/search_loss_curves.png)

*Training loss of the main heads, and its difference to the attention head (`results/search_losses.csv`, `scripts/plot_search_losses.py`).*

A spike (a loss 0.02 above the trial head `block_wide` at the same step, after step 2,000) occurs only at the constant rate 1e-3 (`spikes` of `results/search_scores.csv`, `block_wide` in "Annex: the scores").

![The training loss of each head against its GM-MASE](plots/loss_vs_score.png)

*The training loss of each head of the search against its GM-MASE (`results/search_scores.csv`, `scripts/plot_loss_vs_score.py`).*

The training loss is a weak guide to GM-MASE.

## The gap between the two heads

![The gap between the two heads at each checkpoint](plots/step4_head_gaps.png)

*The gap at each checkpoint, the selected head minus the attention head, with the band of ± the smaller training noise of the two heads (`results/step4_head_gaps.csv`, `scripts/plot_step4_gaps.py`).*

## Protocol

- The head: the residual block of TimesFM as a decoder. One forecast latent of the frozen backbone gives 9 quantiles of 16 values ([`docs/residual_block_head.md`](../../docs/residual_block_head.md)). The selected head: `--head-arch resblock --head-hidden-dim 1280 --head-blocks 8 --head-norm layer --head-rollout-depth 3 --head-copy-share 0.25 --lr 5e-4 --warmup-steps 1000 --schedule cosine --pass-dtype fp16` (6,392,288 parameters). `--head-copy-share 0.25` gives the 3 rolled latents 25% of the loss.
- The backbone: the reference run `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k` (width 320) at 166,000 steps, frozen.
- The training: the settings of the attention head (`results/control_job.jsonl`), and the rate flags of each variation. The settings are 30,000 steps of 256 windows, AdamW, grad-clip 1.0, the pinball loss, and TF32. Each round of the search is one process on one data stream, so the losses of its heads are paired. The 3 head seeds (20260722 to 20260724) change only the initial weights of the head. The 7 rounds and their variations are in [`EXECUTION_LOG.md`](EXECUTION_LOG.md).
- The attention head: the 2-layer transformer on the same backbone (1 seed). It reads the encoder latents followed by the forecast latents. It trained with dropout 0.1, so its training loss includes the effect of the dropout.
- The score: `eval_gift_eval_official.py`, strategy B4, 97 GIFT-Eval configs, 64 windows in one pass. B4 reads the context and rolls out one forecast latent for each patch of the horizon. GM-MASE and GM-CRPS divide the metric of each config by the metric of Seasonal Naive, then take the geometric mean over the configs.
- The selection rule ([`EXECUTION_LOG.md`](EXECUTION_LOG.md), written before any 3-seed score of rounds 5 to 7): a candidate is eligible when its mean GM-MASE is at most 0.9303 + 0.0017 and its mean GM-CRPS is at most 0.6595 + 0.0012. Each margin is the head-seed noise of the 4-block head (the standard deviation of its one-seed scores over the 3 head seeds). Among the eligible heads, the lowest sum of GM-MASE / 0.9303 and GM-CRPS / 0.6595 wins. When two sums differ by less than 0.0005, the head with fewer parameters wins. The two 8-block heads with 1 seed in the candidate list are not eligible.
- The two reference trainings: the selected head, head seed 20260722, 30,000 steps on each stop of each training, then the score on the 97 configs. The 8 stops of each training: 10k, 25k, 50k, 75k, 100k, 125k, 150k and 166k steps. Seed 1 is the backbone above, and seed 2 is `g166b_w320e6f6_ab00_ref_seed2`. The values of the attention head at the same stops: `reports/2026-11-27_paper_ablations/results/gm_crps.csv`. The commands (the folders and the frozen code copy are in [`EXECUTION_LOG.md`](EXECUTION_LOG.md)):

  ```bash
  VARIATION=b8_w1280_layer_k3_c25_lr5_warm1000_cosine GPU=0 bash run_step4.sh <run>
  python3 scripts/collect_step4.py --out . <step-4 folder>
  python3 scripts/step4_noise.py && python3 scripts/step4_agreement.py
  python3 scripts/plot_step4.py && python3 scripts/plot_step4_gaps.py
  ```

- The commands (the folders, the frozen code copies and the checks are in [`EXECUTION_LOG.md`](EXECUTION_LOG.md)). The training and the scores of one round:

  ```bash
  GPU=1 BASE=<round folder> bash run_search.sh <variation>:<seed>[,<seed>] ...
  ```

  The tables and the figures, from the report folder:

  ```bash
  B=/home/jupyter/cf_runs/cf-486
  S="$B/search $B/search2 $B/search3 $B/search4 $B/search5 $B/search6 $B/search7"
  python3 scripts/compile_search.py --out . $S
  python3 scripts/collect_search.py --out . $S
  cp $B/bench_precision/pass.json results/pass_precision.json
  python3 scripts/plot_search_scores.py
  python3 scripts/plot_search_losses.py
  python3 scripts/plot_loss_vs_score.py
  ```

## Annex: the two reference trainings

| Stop | GM-MASE, seed 1 | GM-MASE, seed 2 | GM-CRPS, seed 1 | GM-CRPS, seed 2 |
|---|---|---|---|---|
| 10k | **+0.0340** | **+0.0435** | +0.0074 | **+0.0147** |
| 25k | **+0.0192** | **+0.0255** | -0.0004 | +0.0082 |
| 50k | +0.0141 | +0.0140 | +0.0013 | +0.0039 |
| 75k | +0.0101 | +0.0097 | -0.0007 | -0.0048 |
| 100k | -0.0007 | +0.0068 | -0.0066 | -0.0041 |
| 125k | -0.0001 | +0.0086 | -0.0093 | +0.0036 |
| 150k | +0.0118 | +0.0073 | +0.0005 | -0.0026 |
| 166k | -0.0029 | +0.0094 | -0.0074 | -0.0030 |

*The gap at each checkpoint, the selected head minus the attention head (`results/step4_head_gaps.csv`). A negative gap: the selected head is lower (better). Bold: above the smaller training noise of the two heads (0.0186 for GM-MASE, 0.0105 for GM-CRPS).*

| Metric | Head | Fall, seed 1 | Fall, seed 2 | Training noise |
|---|---|---|---|---|
| GM-MASE | selected head | 0.0929 | 0.0790 | 0.0186 |
| GM-MASE | attention head | 0.0560 | 0.0449 | 0.0189 |
| GM-CRPS | selected head | 0.0489 | 0.0447 | 0.0105 |
| GM-CRPS | attention head | 0.0341 | 0.0270 | 0.0132 |

*The fall of each score from the 10k stop to the 166k stop, and the training noise of each head (`results/step4_scores.csv`, `results/step4_head_gaps.csv`, `results/step4_noise.csv`).*

| Metric | Stops | Checkpoints | Spearman |
|---|---|---|---|
| GM-MASE | all | 16 | 0.8647 |
| GM-MASE | from 50k on | 12 | 0.7133 |
| GM-CRPS | all | 16 | 0.8206 |
| GM-CRPS | from 50k on | 12 | 0.6364 |

*The Spearman rank correlation of the checkpoints between the two heads (`results/step4_agreement.csv`).*

## Annex: the cost of the selected head

The selected head trained in the process of its round: 6 heads with one shared fp16 backbone pass for each step (the Steps/s column of the table in "Annex: the scores"). In the pass benchmark, one step of 256 windows is 2 passes of 128 rows, on windows of a random walk with a season. The GRU in the table is the patch encoder of the backbone. No row is the exact policy of the search (`--pass-dtype fp16`: the GRU, the attention, the FFN and the convolution in fp16, and the residual stream in fp32).

| Policy of the frozen pass | Step (ms) | GRU in it (ms) | Peak memory (GiB) | Largest relative change of the latents |
|---|---|---|---|---|
| fp32 + TF32 (the trial) | 41.0 | 23.8 | 2.51 | 0 (the reference) |
| GRU fp16 | 24.6 | 7.9 | 1.41 | 0.0011 |
| attention, FFN, conv fp16 | 36.9 | 23.8 | 2.57 | 0.0004 |
| attention, FFN, conv bf16 (the backbone training) | 36.9 | 23.8 | 2.57 | 0.0034 |
| GRU fp16, attention, FFN, conv bf16 | 20.5 | 7.8 | 1.41 | 0.0034 |
| all fp16 | 20.0 | 7.8 | 1.41 | 0.0012 |
| GRU bf16, the rest bf16 | 20.0 | 7.9 | 1.41 | 0.0059 |

*Median step of 256 windows for each precision of the frozen pass (`results/pass_precision.json`).*

## Annex: the scores

| Head | Parameters | Steps/s | GM-MASE | GM-CRPS |
|---|---|---|---|---|
| 8 blocks, LayerNorm, 3 rolled latents (25%), rate 5e-4, warm-up, cosine | 6,392,288 | 1.82 | 0.9287 ± 0.0013 | 0.6519 ± 0.0006 |
| attention head | 2,512,784 | | 0.9303 | 0.6595 |

*The selected head: the mean ± the head-seed noise (`results/search_scores.csv`). The attention head has 1 seed.*

Before the search, a trial compared 5 variations. K counts the rolled latents in training. The training loss is the mean of the last 1,000 steps (with K = 3, the mean over f^(0) and the 3 rolled latents).

| Variation of the trial | Hidden width | K | Parameters | GM-MASE | GM-CRPS | Training loss |
|---|---|---|---|---|---|---|
| `block` | 320 | 0 | 195,168 | 0.9456 ± 0.0004 | 0.6704 ± 0.0002 | 0.1686 |
| `block_wide` | 1,280 | 0 | 641,568 | 0.9430 ± 0.0015 | 0.6691 ± 0.0004 | 0.1681 |
| `block_k3` | 320 | 3 | 195,168 | 0.9516 ± 0.0007 | 0.6663 ± 0.0007 | 0.1928 |
| `block_wide_k3` | 1,280 | 3 | 641,568 | 0.9492 ± 0.0023 | 0.6645 ± 0.0018 | 0.1924 |
| `linear` | | 0 | 46,224 | 0.9756 ± < 0.0001 | 0.6921 ± < 0.0001 | 0.1762 |
| attention head | | | 2,512,784 | 0.9303 | 0.6595 | |

*The trial: the mean ± the head-seed noise (`results/trial_variations.csv`).*
