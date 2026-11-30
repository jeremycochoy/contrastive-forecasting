# Scores by GIFT-Eval term (Appendix D of the paper)

`gm_by_term.csv` has one line for each run, scored stop and term: the GM-MASE and the GM-CRPS over the configurations of the term (`short`: 55, `medium`: 21, `long`: 21, `all`: 97). The score is the geometric mean of the value of the run divided by the value of seasonal naive (`paper/data/gift_eval/seasonal_naive.csv`), as in the rest of the paper. The term `all` gives back the scores of Tables 1 and 2.

| Series | Run | Source of the per-configuration results |
|---|---|---|
| Reference, seed 1 | `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k` | elisa `cf_runs/hp64/ff/heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv` |
| Single contrastive loss | `g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k` | the same folder |
| Reference, seed 2, and the 17 ablations | `g166b_w320e6f6_ab00_ref_seed2` to `g166b_w320e6f6_ab17_no_sigreg` | elisa `cf_runs/cf-482/ff/heads/eval/<run>_bb<k>k_h30k_control/gift/all_results.csv` |
| Moirai-style, value space | `cf421ew_moirai_k3` | `reports/2026-09-06_moirai_small_size/results/per_config/radar/moirai421ew_native<k>k.csv` |

To compute the table and draw the figures again, with a copy of elisa `cf_runs` that holds these files:

```bash
python3 paper/scripts/horizon_scores.py --runs <copy of cf_runs>
python3 paper/scripts/plot_horizon.py
```

The second command writes `paper/figures/horizon_models.pdf`, `horizon_ablations_mase.pdf` and `horizon_ablations_crps.pdf`.
