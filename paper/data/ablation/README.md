# Ablation scores of this version

The data of the ablation section (`sec:ablation`: `tab:ablation`, `tab:ablation-contrastive`,
`fig:ablation-mase-best`, `fig:ablation-crps-best`, `fig:ablation-contrastive-best`), of the
appendix `app:ablation-curves` (`fig:ablation-mase-steps`, `fig:ablation-crps-steps`) and of the
appendix `app:horizon` (the ablation rows of `tab:horizon`, `fig:horizon-ablations-mase`,
`fig:horizon-ablations-crps`).

## Source

The runs of contrastive-forecasting#513 on elisa, under `/home/jupyter/cf_runs/cf-513/<run>/`,
copied read only with `scp`:

- `eval/<k>k/ts_<code>/gift_eval_results/all_results.csv`: the 97 GIFT-Eval configurations,
  context 32,768.
- `results_box/score_<run>_<k>k_ts_<code>.txt` (or `score_<run>_r2_<k>k_...` after a resume):
  the GM scores that the run wrote, 4 decimals. `ablation_scores.py` checks each of its GMs
  against this file and stops on a mismatch.

Stops: 10k, 20k, 40k and 80k steps. Code `f2c21236`, except the GRU patch embedding
(`3f352926`), the dropout of 0.1 (`df669ea0`) and the run with no sphere (`e2c14843`).
The rows are those of the table of the cf#513 orchestrator at 20:35 UTC on 2026-12-22
(the user's ground truth). The names and the run of each row are in `RUNS` of
`paper/scripts/ablation_scores.py`.

## Files

- `scores_by_step.csv`: for each run and stop, the GM-MASE and the GM-CRPS over the 97
  configurations and over each term. Against `../gift_eval/seasonal_naive.csv`.
- `log_sums.csv`: for each run, stop and metric, the sum of log(score / seasonal naive)
  over the configurations of each of the 23 datasets (the 6 M4 sets are one dataset). The
  bootstrap of `plot_ablation.py` draws the datasets from it.
- `verdicts.csv`: for each run and metric, the score at 80k and at the best stop, the gap
  to the reference, the certainty that it is worse, and (L_align) whether the gap is above
  the noise.

## Rules

- Reference of L_align: the mean of its two trainings (seeds 1 and 2). Noise of one
  training: the gap between the two at 80k (the user: the noise is measured at 80k). It is
  also the largest gap over the four stops; `plot_ablation.py` stops if that changes, since
  the captions say "the largest gap at the same stop". Bold: worse than the mean by more
  than the noise. The user, 2026-12-23: "we keep the two seeds and noise band for the
  L_align. We only remove for L_contrastive."
- Reference of L_contrastive: one training. Its second seed
  (`..._tau25_cw20_..._abC0_seed2`, 80k: 0.8164 / 0.5691) is left out by the user's
  decision of 2026-12-23: it may be a failed run, and more seeds come later. So the
  L_contrastive figures have no band, and `tab:ablation-contrastive` has no bold.
- Best stop: the stop with the lowest GM-MASE, for both metrics (as in the first version).
- Certainty: the share of 100,000 draws of the 23 datasets, with replacement, in which the
  run is above its reference. Each draw picks the best stop again. Seed 513.

## Commands

```
python3 paper/scripts/ablation_scores.py <local copy of the elisa files>
python3 paper/scripts/plot_ablation.py
```
