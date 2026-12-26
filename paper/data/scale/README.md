# Scores of our model at three sizes (appendix "Our model at three sizes")

- `cf513_scores_by_horizon.csv`: copy of elisa `cf_runs/cf-513/orchestrator/plots/scores_by_horizon.csv` (23 Dec 2026). Columns run, context, term, metric, stop_k, value.
- `scale_by_step.csv`: the rows of the appendix at context 32,768, term "all". Built from the file above for the 3+3 runs and from `../timestral_backbone/scores_by_step.csv` for the 6+6 runs ([E], [contrastive]).

| Code | Run (elisa `cf_runs/cf-513/`) | Parameters (train.log) |
|---|---|---|
| [S64] | `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 369,611 |
| [S128] | `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 1,450,315 |
| [SC64] | `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 369,611 |
| [SC128b] | `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 1,450,315 |
| [E] | `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 11,531,339 |
| [contrastive] | `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | 11,531,339 |
