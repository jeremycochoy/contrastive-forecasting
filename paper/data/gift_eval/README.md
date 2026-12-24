# GIFT-Eval tables of the paper

Each CSV has the 97 GIFT-Eval configurations of one model, one row per configuration. `paper/scripts/plot_gift_eval_radar.py` reads them and draws `paper/figures/gift_eval_radar.png` (Section 6.1 of the paper). The score of a model is the geometric mean, over the 97 rows, of `eval_metrics/MASE[0.5]` divided by the same column of `seasonal_naive.csv`. Join the tables on the `dataset` column: the row orders differ.

| File | Model | Source of the copy |
|---|---|---|
| `green_w64_cd135_166k.csv` | Our model at width 64, run green (`g166b_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_cd135`, exponential cooldown from 135k), backbone at 166k, head `h30k_control`. GM-MASE 1.0057. | elisa: `/home/jupyter/cf_runs/hp64/ff/heads/eval/<run>_bb166k_h30k_control/gift/all_results.csv` |
| `green_w384_cd125_166k.csv` | Our model at width 384, run green-384 (`g166b_w384e1f5_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_cd125`, cooldown from 125k), at 166k. GM-MASE 0.9401. | same folder on elisa |
| `grey_w64_166k.csv` | Not in the paper any more: run grey (`g166b_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10harm_rollfix`), backbone at 166k, head `h30k_control`. GM-MASE 1.0164. | elisa: `/home/jupyter/cf_runs/hp64/ff/heads/eval/<run>_bb166k_h30k_control/gift/all_results.csv` |
| `value_space_w64_166k.csv` | Moirai-style value-space model, width 64 (`cf462_mpe_w64`), at 166k. GM-MASE 1.0090. | `reports/2026-11-14_moirai_width64/results/per_config/cf462_mpe_w64_native166k.csv` |
| `value_space_w384_166k.csv` | Moirai-style value-space model, width 384 (`cf421ew_moirai_k3`), at 166k. GM-MASE 0.9362. | `reports/2026-09-06_moirai_small_size/results/per_config/radar/moirai421ew_native166k.csv` |
| `ours_w320e6f6_seed1_166k.csv` | Ours, 6 encoder + 6 forecaster layers, width 320 (the #425 reference `g166b_w320e6f6_lr1em3_tau99995_bs256_rep01_sigfix_ss_sphere_align10_rollfix_wu10k`), at 166k. GM-MASE 0.9303, GM-CRPS 0.6595. | elisa `cf_runs/hp64/ff/heads/eval/` |
| `ours_w320e6f6_joint_tau03_166k.csv` | Ours, 6 + 6 layers, width 320, the joint loss on the teacher at τ = 0.3 (`g166b_w320e6f6_lr1em3_tau99995_bs256_sigfix_ss_sphere_joint_tau03_rollfix_wu10k` of #425), at 166k. GM-MASE 0.9394, GM-CRPS 0.6807. | elisa `cf_runs/hp64/ff/heads/eval/` |
| `ours_w320e6f6_joint_tau03_125k.csv` | The same joint-loss run at its best stop, 125k. GM-MASE 0.9353, GM-CRPS 0.6753. In the two radars (Section 7.1 of the paper). | elisa `cf_runs/hp64/ff/heads/eval/<run>_bb125k_h30k_control/gift/all_results.csv` |
| `ours_v2_align_80k.csv` | This version: our model with L_align ([E+Lrep] of contrastive-forecasting#513, `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`, code f2c21236), at 80k, context 32,768, univariate, Timestral decode. GM-MASE 0.7717, GM-CRPS 0.5336. Table 2 and the radars. | elisa `cf_runs/cf-513/<run>/eval/80k/ts_f2c21236/gift_eval_results/all_results.csv` |
| `ours_v2_contrastive_80k.csv` | This version: our model with the single contrastive loss (`timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`), at 80k. GM-MASE 0.7728, GM-CRPS 0.5368. | same layout on elisa |
| `ours_v2_align_E_80k.csv` | Ablation row "No L_rep" = [E] (`timestral_w32768_d256h8_align_cov_rep0_sphere_p16_..._d2z80k`), at 80k. GM-MASE 0.7773, GM-CRPS 0.5364. | same layout on elisa |
| `ours_v2_align_C_Lrep_80k.csv` | Ablation row "No sphere" = [C] + L_rep (`timestral_w32768_d256h8_align_cov_rep1c_p16_..._d2z80k`, code e2c14843), at 80k. GM-MASE 0.7747, GM-CRPS 0.5361. | elisa `cf_runs/cf-513/<run>/eval/80k/ts_e2c14843/gift_eval_results/all_results.csv` |
| `ours_v2_align_C_80k.csv` | Ablation row "Sphere and L_rep removed" = [C] (`timestral_w32768_d256h8_align_cov_rep0_p16_..._d2z80k`, code e2c14843), at 80k. GM-MASE 0.7849, GM-CRPS 0.5464. | same layout on elisa |
| `ours_v2_contrastive_matched_norep_80k.csv` | Contrastive ablation row "Matched negatives, no representation pair" (`timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_..._d2z80k`), at 80k. GM-MASE 0.7737, GM-CRPS 0.5344. | elisa `.../eval/80k/ts_f2c21236/...` |
| `timestral_w192_8l_8heads_80k.csv` | Timestral, width 192, 8 layers, 8 heads of 24, no convolution (`moirai_cov8h_d2z_32k`, timestral-reproduction issue 25), at 80k, context 32,768, univariate. GM-MASE 0.7712, GM-CRPS 0.5310. Radar of Section sec:timestral. | elisa `rnd_runs/timestral-reproduction-25/score_runs_box/moirai_cov8h_d2z_32k-step80000-ctx32768/all_results.csv` |
| `timestral_w192_8l_conv3_80k.csv` | The same with the convolution (`moirai_cov8h_d2z_32k_conv3`), at 80k, context 32,768. GM-MASE 0.7659, GM-CRPS 0.5283. | same layout on elisa |
| `timestral_w192_8l_80k.csv` | Timestral, width 192, 8 layers, 8 heads of 24, with the convolution and the sign flip (`moirai_cov8h_d2z_32k_conv3_flip`, timestral-reproduction issue 25), at 80k, context 32,768, univariate. GM-MASE 0.7634, GM-CRPS 0.5257. | elisa `rnd_runs/timestral-reproduction-25/score_runs_box/moirai_cov8h_d2z_32k_conv3_flip-step80000-ctx32768/all_results.csv` |
| `timestral_w256_6l_80k.csv` | Timestral, width 256, 6 layers (`moirai_cov8h_d2z_32k_conv3_flip_w256_6l`, timestral-reproduction issue 25), at 80k, context 32,768, univariate. GM-MASE 0.7526, GM-CRPS 0.5148. | elisa `rnd_runs/timestral-reproduction-25/score_runs_box/<run>-step80000-ctx32768/all_results.csv` |
| `timestral_w256_12l_80k.csv` | Timestral, width 256, 12 layers (`moirai_cov8h_d2z_32k_conv3_flip_w256_12l`), at 80k, context 32,768. GM-MASE 0.7469, GM-CRPS 0.5111. | same layout on elisa |
| `seasonal_naive.csv` | Seasonal naive. | `reports/2026-09-06_moirai_small_size/results/per_config/seasonal_naive.csv` |
| `timestral_5m_released.csv` | The released Timestral-5M, context 8,192, univariate. GM-MASE 0.7146, GM-CRPS 0.4864. Table `tab:timestral`, and the grey line of the radars. The other models of the radars use context 32,768. | jeremycochoy/timestral-reproduction `reports/2026-11-28_timestral_5m_gift_only/results/scores/released-5m-univariate-ctx8192/all_results.csv` (the same file as elisa `rnd_runs/timestral-reproduction-1/score_runs_box/released-5m-univariate-ctx8192/all_results.csv`) |

To draw the figure again:

```bash
python3 paper/scripts/plot_gift_eval_radar.py
python3 paper/scripts/plot_gift_eval_radar.py --metric crps
```

The first command draws `paper/figures/gift_eval_radar.png` (MASE) and the second `paper/figures/gift_eval_radar_crps.png` (CRPS, `eval_metrics/mean_weighted_sum_quantile_loss`). By default (`--models v2`), both draw the models of this version: our model with L_align and with the single contrastive loss, and the two Timestral references (the `ours_v2_*` and `timestral_w256_*` tables at 80k). `--models paper` draws the models of the first version (arXiv v1): our 6 + 6 model at width 320, the joint-loss run at its best stop and the Moirai copy at width 384. `--models 6p6` draws the joint-loss run at 166k in place of its best stop. `--models timestral` draws the five Timestral runs at 80k of Table tab:timestral in `paper/figures/timestral_radar.png` and `timestral_radar_crps.png`.
