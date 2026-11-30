# A head of 8 residual blocks has the GM-MASE of the attention head and a lower GM-CRPS

The search of the head selects 8 residual blocks of width 1,280: GM-MASE 0.9287 ± 0.0013 over 3 head seeds, equal to the attention head (0.9303, 1 seed) inside the noise, and GM-CRPS 0.6519 ± 0.0006 against 0.6595. The search trained 45 heads of 27 variations on the same frozen backbone and scored each head on the same 97 GIFT-Eval configs.

![The scores of the 45 heads of the search](plots/search_scores.png)

*The heads after 30,000 steps: a dot for each head seed, a diamond and a bar for the mean ± 1 std of 3 seeds, a vertical line for the attention head (`results/search_scores.csv`, `scripts/plot_search_scores.py`).*

The GM-MASE gap of 0.0016 is below the 0.0017 margin of the selection rule, and the rule selected this head from the 27 variations on these same 97 configs.

![The training losses of the main heads of the search](plots/search_loss_curves.png)

*The training loss (head seed 20260722, mean of 500 steps) and its difference to the attention head on the same batches (`results/search_losses.csv`, `scripts/plot_search_losses.py`).*

The loss spikes occur only at the constant rate 1e-3, and the heads with the warm-up and the cosine rate have none (`spikes` of `results/search_scores.csv`).

![The training loss of each head against its GM-MASE](plots/loss_vs_score.png)

*The training loss of each head of the search against its GM-MASE (`results/search_scores.csv`, `scripts/plot_loss_vs_score.py`).*

The training loss is a weak guide to GM-MASE: Pearson r = +0.47 and Spearman ρ = +0.37 over the 45 heads, and +0.59 and +0.55 over the 38 heads with no dropout.

## The cost of the selected head

The selected head trained at 1.82 steps/s (`steps_per_second` of `results/search_scores.csv`), in the process of its round: 6 heads with one shared fp16 backbone pass a step. In the pass benchmark, the policies with the GRU in fp16 take 20.0 to 24.6 ms for a step of 256 windows, against 41.0 ms in fp32 + TF32 (the trial).

| Policy of the frozen pass | Step (ms) | GRU in it (ms) | Peak memory (GiB) | Largest relative change of the latents |
|---|---|---|---|---|
| fp32 + TF32 (the trial) | 41.0 | 23.8 | 2.51 | 0 (the reference) |
| GRU fp16 | 24.6 | 7.9 | 1.41 | 0.0011 |
| attention, FFN, conv fp16 | 36.9 | 23.8 | 2.57 | 0.0004 |
| attention, FFN, conv bf16 (the backbone training) | 36.9 | 23.8 | 2.57 | 0.0034 |
| GRU fp16, attention, FFN, conv bf16 | 20.5 | 7.8 | 1.41 | 0.0034 |
| all fp16 | 20.0 | 7.8 | 1.41 | 0.0012 |
| GRU bf16, the rest bf16 | 20.0 | 7.9 | 1.41 | 0.0059 |

*The median step of 256 windows in 2 passes of 128 rows, on windows of a random walk with a season (`results/pass_precision.json`). No row is the exact policy of the search (`--pass-dtype fp16`: the GRU, the attention, the FFN and the convolution in fp16, and the residual stream in fp32).*

The first round of the search was a trial of 5 variations, and its rule selected the wide residual block of width 1,280 before the deeper rounds (the scores in the annex).

## Protocol

- The head: the residual block of TimesFM as a decoder. One forecast latent of the frozen backbone gives 9 quantiles of 16 values ([`docs/residual_block_head.md`](../../docs/residual_block_head.md)). The selected head: `--head-arch resblock --head-hidden-dim 1280 --head-blocks 8 --head-norm layer --head-rollout-depth 3 --head-copy-share 0.25 --lr 5e-4 --warmup-steps 1000 --schedule cosine --pass-dtype fp16` (6,392,288 parameters). A rolled latent f^(j) results from j applications of the forecaster to its own output after the direct output f^(0), and `--head-copy-share 0.25` gives the 3 rolled latents 25% of the loss.
- The backbone: the reference run `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k` (width 320) at 166,000 steps, frozen.
- The training: the settings of the attention head (`results/control_job.jsonl`): 30,000 steps of 256 windows, AdamW, grad-clip 1.0, the pinball loss, and TF32, with the rate flags of each variation on top. Each round of the search is one process on one stream, so the losses of its heads are paired. The 3 head seeds (20260722 to 20260724) change only the initial weights of the head. The 7 rounds and their variations are in [`EXECUTION_LOG.md`](EXECUTION_LOG.md).
- The attention head: the 2-layer transformer of 2,512,784 parameters on the same backbone (1 seed), trained with dropout 0.1 on the encoder latents followed by the forecast latents.
- The score: `eval_gift_eval_official.py`, strategy B4, 97 GIFT-Eval configs, 64 windows in one pass. B4 reads the context and rolls out one forecast latent for each patch of the horizon. GM-MASE and GM-CRPS are the geometric means over the configs of the metric divided by the metric of Seasonal Naive.
- The selection rule ([`EXECUTION_LOG.md`](EXECUTION_LOG.md), written before any 3-seed score of rounds 5 to 7): a candidate is eligible when its mean GM-MASE is at most 0.9303 + 0.0017 and its mean GM-CRPS is at most 0.6595 + 0.0012, with the margins the standard deviations of the one-seed scores of the 4-block head in round 3. Among the eligible heads, the lowest sum of GM-MASE / 0.9303 and GM-CRPS / 0.6595 wins, and a difference below 0.0005 goes to fewer parameters. The two 8-block heads of round 3 in the candidate list have 1 seed and are not eligible on it. The selection and the later checkpoint curves use the same benchmark.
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

## Annex: the scores

| Head | Parameters | GM-MASE | GM-CRPS |
|---|---|---|---|
| 8 blocks, LayerNorm, 3 rolled latents (25%), rate 5e-4, warm-up, cosine | 6,392,288 | 0.9287 ± 0.0013 | 0.6519 ± 0.0006 |
| attention head | 2,512,784 | 0.9303 | 0.6595 |

*The selected head: mean ± 1 std over the 3 head seeds (`results/search_scores.csv`). The attention head has 1 seed.*

| Variation of the trial | Hidden width | K | Parameters | GM-MASE | GM-CRPS | Training loss |
|---|---|---|---|---|---|---|
| `block` | 320 | 0 | 195,168 | 0.9456 ± 0.0004 | 0.6704 ± 0.0002 | 0.1686 |
| `block_wide` | 1,280 | 0 | 641,568 | 0.9430 ± 0.0015 | 0.6691 ± 0.0004 | 0.1681 |
| `block_k3` | 320 | 3 | 195,168 | 0.9516 ± 0.0007 | 0.6663 ± 0.0007 | 0.1928 |
| `block_wide_k3` | 1,280 | 3 | 641,568 | 0.9492 ± 0.0023 | 0.6645 ± 0.0018 | 0.1924 |
| `linear` | | 0 | 46,224 | 0.9756 ± < 0.0001 | 0.6921 ± < 0.0001 | 0.1762 |
| attention head | | | 2,512,784 | 0.9303 | 0.6595 | |

*The trial: mean ± 1 std over the 3 head seeds (`results/trial_variations.csv`). K counts the rolled latents in training. The training loss is the mean of the last 1,000 steps (with K = 3, the mean over the 4 rolled copies). The loss of the attention head is not comparable (dropout and another input), so its cell is empty.*
