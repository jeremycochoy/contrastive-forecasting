# The figures of the cf#513 ablation (orchestrator)

The scripts draw the figures of the ablation runs, of the width-512 runs with muP, of the small models and of the
forecast-head appendix. They read the score files and the result rows that the box runners copy to elisa:
`~/cf_runs/cf-513/<run>/results_box/` and `~/cf_runs/cf-513/<run>/eval/<k>k/<label>/gift_eval_results/`. Each
score uses the Timestral decode, all horizons, and the context of its label (`ts` for 32,768, `ts_c8192`, `ts_c1024`).

| Figure (`plots/`) | Script (`scripts/`) | It shows |
|---|---|---|
| `dots_ablation_lalign_{mase,crps}.png` | `plot_ablation_dots.py` | Each ablation run at 80k against the mean of the 2 seeds of [E+Lrep], as in the figure of the paper. The grey band is the largest gap between the 2 seeds at the same stop from 40k on. The certainty comes from 100,000 draws of the 23 GIFT-Eval datasets. |
| `curves_ablation_{lalign,contrastive}_{mase,crps}.png` | `plot_ablation_curves.py` | Each ablation run against the steps, with the 2 reference seeds and their range. |
| `scores_scaling_F.png` | `plot_scores_by_horizon.py` | [F] and [F+Lrep] (width 512, muP based on [E]) and the 9 + 9 run, against [E] and [E+Lrep]. |
| `scores_small_models.png` | `plot_scores_by_horizon.py` | The small models (3 + 3 layers): L_align against the contrastive loss, at the widths 64 and 128. |
| `heads_appendix.png` | `plot_heads_appendix.py` | 3 forecast heads on one frozen backbone ([E+Lrep] at 80k), by term. |

Run a script from its folder on elisa, for example `python3 plot_ablation_dots.py`. The plots of this folder are
those of 2026-12-23 near 11:00 UTC. The GRU run, the dropout run at 80k and the second seed of blue at 80k come
later.
