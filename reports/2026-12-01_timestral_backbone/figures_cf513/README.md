# The figures of the cf#513 ablation (orchestrator)

The scripts draw the figures of the ablation runs, of the width-512 runs with muP, of the small models and of the
forecast-head appendix. They read the `scores.csv` file of each run on the PR branch first. Then they read the score
files that the box runners copy to elisa: `~/cf_runs/cf-513/<run>/results_box/` and
`~/cf_runs/cf-513/<run>/eval/<k>k/<label>/gift_eval_results/`. Each score uses the Timestral decode, all horizons, and
the context of its label (`ts` for 32,768, `ts_c8192`, `ts_c1024`).

| Figure (`plots/`) | Script (`scripts/`) | It shows |
|---|---|---|
| `dots_ablation_{lalign,contrastive}_{mase,crps}.png` | `plot_ablation_dots.py` | Each ablation run at 80k against the mean of the reference seeds: seeds 1 and 2 of [E+Lrep], seeds 1, 2 and 3 of the contrastive reference. The grey band is the seed gap at 80k (the highest score minus the lowest score of the reference seeds). The certainty comes from 100,000 draws of the 23 GIFT-Eval datasets. |
| `curves_ablation_{lalign,contrastive}_{mase,crps}.png` | `plot_ablation_curves.py` | Each ablation run against the steps, with the reference seeds and their range. |
| `seed_pairs.png` | `plot_seed_pairs.py` | The seeds of each reference at each stop, with the seed gap at each stop. |
| `scores_scaling_F.png` | `plot_scores_by_horizon.py` | [F] and [F+Lrep] (width 512, muP based on [E]) against [E] and the [E+Lrep] mean of 2 seeds. [L9-Fixed] is not in it: see `l9fixed_scores.png` in `../plots/`. |
| `scores_small_models.png` | `plot_scores_by_horizon.py` | The small models (3 + 3 layers): L_align against the contrastive loss at the widths 64 and 128, with [S64+Lrep] and [S64-muP-1.45M] (added 2026-12-26, solid since 2026-12-26). |
| `heads_appendix.png` | `plot_heads_appendix.py` | 3 forecast heads on one frozen backbone ([E+Lrep] at 80k), by term. |

Run a script from its folder on elisa, for example `python3 plot_ablation_dots.py`. A script writes its figures in
its own folder. 10 plots of this folder are of 2026-12-24. `scores_scaling_F.png` and `scores_small_models.png` are
of 2026-12-26. The reports `reports/2026-12-23_timestral_ablations/` and `reports/2026-12-01_timestral_backbone/`
use the same scripts, and the shared figures are byte-equal across the 3 folders (checked 2026-12-26).
