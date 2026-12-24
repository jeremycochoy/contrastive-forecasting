# Forecast heads (appendix `app:heads`)

Three forecast heads on the same frozen backbone: our model with L_align at 80,000 steps
(cf#513 `[E+Lrep]`, `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`,
code `f2c21236`, decode timestral, context 32,768).

| Head | Parameters | Steps | Per-config results | Score file |
|---|---|---|---|---|
| Residual blocks | 5,448,096 | 15,000 | `../gift_eval/ours_v2_align_80k.csv` | `score_resblock15k.txt` |
| Residual blocks | 5,448,096 | 30,000 | `resblock30k_80k.csv` | `score_resblock30k.txt` |
| Linear | 86,352 | 15,000 | `linear15k_80k.csv` | `score_linear15k.txt` |

Source on elisa, under `/home/jupyter/cf_runs/cf-513/<run>/`: `eval/80k/ts_f2c21236/`,
`eval_resblock30k/ts_f2c21236/` and `eval_linear15k/ts_f2c21236/` (`gift_eval_results/all_results.csv`),
and `results_box/score_<run>_80k[_resblock30k|_linear15k]_ts_f2c21236.txt`. The 30k and linear
heads trained on box cf-513ax on 2026-12-23 (cf-513 orchestrator). Logs: `logs_box_cf-513ax_80k_*`.
Each step reads 256 windows of 32,768 values. Learning rate: residual blocks 5e-4 after 1,000
warm-up steps, linear head 1e-3. Both decay linearly to 0.

`paper/scripts/plot_heads.py` checks each GM against its score file (a mismatch stops it), writes
`scores.csv` (GM-MASE and GM-CRPS, overall and by term) and `paper/figures/heads_by_term.pdf`.
