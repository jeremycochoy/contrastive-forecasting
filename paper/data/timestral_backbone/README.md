# Scores by training step of this version (contrastive-forecasting#513)

`scores_by_step.csv`: GM-MASE (`metric` mase) and GM-CRPS (`metric` crps) over the GIFT-Eval configurations of each
term (`all` = the 97 configurations, `short` 55, `medium` 21, `long` 21), at each scored stop (`stop_k`, thousands of
steps), for each context (`context`: 32,768, 8,192 and 1,024 values). Univariate scoring, Timestral decode.

| code | run | source |
|---|---|---|
| `[E+Lrep]` | our model with L_align, the reference of the paper: `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (code f2c21236) | elisa `cf_runs/cf-513/scores_by_horizon.csv` (the table of the preliminary report of #513) |
| `[E]` | the same without L_rep | same |
| `[C+Lrep]` | the reference without the latent sphere (code e2c14843) | same |
| `[C]` | without the sphere and without L_rep (code e2c14843) | same |
| `[contrastive]` | our model with the single contrastive loss: `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | elisa `cf_runs/cf-513/<run>/results_box/score_<run>_<k>k_ts[_c<context>]_f2c21236.txt` |
| `[contrastive, matched negatives, no representation pair]` | `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` | same |
| `Timestral 32k` | Timestral width 192, 8 heads of 24, our data and schedule: `moirai_cov8h_d2z_32k` (timestral-reproduction issue 25) | elisa `cf_runs/cf-513/scores_by_horizon.csv`, from `rnd_runs/timestral-reproduction-25/score_runs_box/` |
| `Timestral 32k conv3` | the same with the depthwise causal conv of kernel 3: `moirai_cov8h_d2z_32k_conv3` | same |
| `Timestral w256 6L` | width 256, 8 heads of 32, 6 layers, conv and sign flip: `moirai_cov8h_d2z_32k_conv3_flip_w256_6l` | same |
| `Timestral w256 12L` | the same with 12 layers: `moirai_cov8h_d2z_32k_conv3_flip_w256_12l` | same |

Our runs have the stops 10k, 20k, 40k, 60k and 80k. The Timestral runs also have 30k, 50k and 70k at the context 8,192.
`paper/scripts/plot_timestral_curves.py` draws `paper/figures/timestral_curves.pdf` (the context 32,768, term `all`),
and `paper/scripts/plot_horizon.py --v2` draws `paper/figures/horizon_models.pdf` (the three terms).
