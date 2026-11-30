# GM-MASE by training step

`gm_mase_by_step.csv`: the GM-MASE over the 97 GIFT-Eval configurations at each scored stop (thousands of steps).

| width | series | run | source |
|---|---|---|---|
| 64 | ours | green, `g166b_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix` | elisa `cf_runs/hp64/ff/results/score_<run>_bb<k>k_h30k_control.txt` |
| 64 | ours_cooldown | green, exponential cooldown from its 135k save (`..._cd135`). The 1-sqrt cooldown (`_cdsqrt135`) scores 1.0084 and 1.0036 | same folder |
| 64 | moirai_style | `cf462_mpe_w64` | `reports/2026-11-14_moirai_width64/results/score_cf462_mpe_w64_bb<k>k_native.txt` |
| 384 | ours | green-384, `g166b_w384e1f5_..._align10_rollfix` | elisa `cf_runs/hp64/ff/results` |
| 384 | ours_cooldown | green-384, exponential cooldown from its 125k save (`..._cd125`) | same folder |
| 384 | moirai_style | `cf421ew_moirai_native` (paper: `cf421ew_moirai_k3`) | `reports/2026-09-06_moirai_small_size/results/gm_trajectories.tsv` |
| 320 | ours | the #425 reference `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k`, seed 1, constant lr (no cooldown) | `reports/2026-11-27_paper_ablations/results/ablation_gm_mase.csv` (`reference` column; CRPS: `ablation_gm_crps.csv`) |

The 250-step stop of green (1.2572) is left out.

`gm_crps_by_step.csv`: the GM-Relative CRPS over the same 97 configurations, for each line of `gm_mase_by_step.csv`: the geometric mean of the CRPS of the run (`eval_metrics/mean_weighted_sum_quantile_loss`) over the CRPS of the seasonal naive (`../gift_eval/seasonal_naive.csv`), as on the GIFT-Eval leaderboard. `reports/2026-11-27_paper_ablations/scripts/gm_crps.py` computes it from the per-configuration results of each stop and checks that their GM-MASE equals `gm_mase_by_step.csv`.

`plot_gm_curves.py` draws `paper/figures/gm_curves.pdf` from the MASE table and, with `--metric crps`, `paper/figures/gm_curves_crps.pdf` from the CRPS table. The figure draws the 320 `ours` rows and the 384 `moirai_style` rows; the width-64 rows and the cooldown rows stay as data.

The `(320, joint_tau03)` rows are the single-contrastive-loss run
(#425 `g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k`):
geometric means over the 97 configs of elisa
`cf_runs/hp64/ff/heads/eval/<run>_bb<step>k_h30k_control/gift/all_results.csv`
against `../gift_eval/seasonal_naive.csv`. The MASE values equal the
`ff/results/score_*_h30k_control.txt` ones.

The `(320, resblock_head)` rows of the MASE table are the reference run
scored with the head without attention of Appendix B (cf#486 step 4):
elisa `cf_runs/cf-486/step4b/<ref run>/results/score_*.txt`.
