# At a window of 4,096 values, the Timestral backbone with the contrastive loss at tau 2.5 and the weight 20 matches our best Timestral-5M training on GM-MASE from 25k to 100k, then diverges at 125k

From 25k to 100k, the full-context GM-MASE of the 20 / 0.025 / 0.25, tau 2.5 run is within the noise of our best Timestral-5M training (0.7998, `results/timestral_refs.csv`). The differences are between −0.0118 and −0.0006. At 75k, its GM-MASE (0.7880, `results/timestral_w4096_tau25_cw20/scores.csv`) is the lowest of all the Timestral backbone runs of the report, at any stop. Released Timestral-5M (0.7146, `results/timestral_refs.csv`) stays lower. The run diverges at 125k: its full-context GM-MASE is 0.0236 above its best stop, more than the noise threshold. Its GM-CRPS is 0.0393 above its 25k score (`results/timestral_w4096_tau25_cw20/stop_125k.md`).

![](plots/scores_w4096.png)
*Full-context GM-MASE (top row) and GM-CRPS (bottom row) of the window 4,096 runs: all 97 configurations, then each term (`results/scores.csv`, `results/<run>/scores.csv`). The reference (4 / 1 / 1) is the window 4,096 contrastive loss run. In the 2 panels of all 97 configurations, 2 bands extend one noise threshold (0.0186 GM-MASE, 0.0105 GM-CRPS) above and below the 4 / 1 / 1 line and the line of our best Timestral-5M training (`results/score_table.txt`). The noise thresholds are for the scores of all 97 configurations, so the term panels have no band. The no-teacher points are above the scale: each panel shows them on its top edge, with their values.*

From 25k to 75k, L_align at window 4,096 matches our best Timestral-5M training on GM-MASE, within the noise threshold. The 1 / 0.025 / 0.25, tau 2.5 run diverges at 75k. The 4 / 1 / 1 reference and the 1 / 0.025 / 0.25 run at tau 0.3 diverge at 50k, one stop earlier. With DropKey 0.7, the 1 / 0.025 / 0.25 run does not diverge at 50k, its last stop. At 25k and 50k, the full-context scores of the 1 / 0.025 / 0.25, tau 2.5 run are within the noise of L_align at window 4,096.

The 20 / 0.025 / 0.25, tau 2.5 run with matched negatives, no representation pair and DropKey 0.25 diverges at 100k, 50k steps before the same run with no DropKey. At 100k, its 2 full-context scores are worse than that run beyond the noise (+0.0344 GM-MASE, +0.0191 GM-CRPS). The run stopped after its 110k save (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_100k.md`).

The same run with the default negatives diverges at 50k at the full context, 50k steps before its control, the DropKey 0.25 run with matched negatives. At 50k, its 2 full-context scores are worse than the control beyond the noise (+0.0639 GM-MASE, +0.0438 GM-CRPS), and its 2 scores with `--context 1024` are within the noise of the control (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_50k.md`). At 75k, its 2 full-context scores are within the noise of the control, and its GM-MASE is still 0.0236 above its best stop (25k). The run ended at its 90k save (`results/timestral_w4096_tau25_cw20_norep_dk025/logs/stop_at.log`).

At 75k, its last stop, the L_align run with covariates, L_rep weight 1 and a constant positive has a better full-context GM-MASE than L_align at window 4,096 (−0.0204), beyond the noise. Its full-context GM-CRPS and its 2 scores with `--context 1024` are within the noise of L_align at window 4,096. With the covariates also at inference (the multivariate protocol), its GM-MASE is 0.0124 higher than in the univariate protocol (`results/timestral_w4096_align_cov_rep1c/stop_75k.md`, `results/timestral_w4096_align_cov_rep1c/scores.csv`).

The 20 / 0.025 / 0.25, tau 2.5 run with matched negatives and no representation pair diverges at 150k and at 166k, its last stop. Its best stop is 25k, where its full-context GM-CRPS (0.5474) is the lowest of all the Timestral backbone runs of the report, at any stop. At each of its 8 stops, its full-context GM-MASE is lower than the GM-MASE of the same run with the representation pair (the matched run). Only the difference at 125k is beyond the noise. At each stop, no score of the run is worse than the matched run beyond the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_166k.md`, `results/scores.csv` and the `scores.csv` of each run folder).

- The query tokens are learned vectors: the query token of a patch gives the forecast latent of that patch.
- L_align is 2 minus 2 times the cosine similarity between the forecast latent and the next-patch teacher latent.
- L_rep applies InfoNCE to each latent and its teacher latent.
- The contrastive loss is one InfoNCE fraction. Its temperature tau is 0.3, unless the run label gives another tau. Its numerator holds the pair of L_align (the forecast latent and the next-patch teacher latent) and the pair of L_rep (a latent and its teacher latent).
- The run label a / b / c gives the weights of the contrastive loss, of SIGReg on the patch embeddings e and of SIGReg on the latents h.
- The run labels "horizons 1 to N" give the random training-block lengths in patches: blocks of 1 to 8 patches at a window of 1,024 values (64 patches of 16 values), blocks of 1 to 32 patches at a window of 4,096 values (256 patches).
- The terms split the 97 GIFT-Eval configurations into 55 short, 21 medium and 21 long.
- The released Timestral-5M reference uses a context of 8,192 values, longer than our runs.
- All scores use B4 (latent rollout): the forecaster reuses predicted latents patch by patch, and the resblock head (a stack of residual blocks) predicts patch quantiles. The user (2026-12-02 11:40:48 UTC):

"We never use the values as input."

## The 2 runs with a window of 4,096 values

![](plots/scores_by_term.png)
*GM-MASE and GM-CRPS overall and by term: through 75k for the window 4,096 runs, only 10k for the stopped contrastive loss run with horizons 1 to 4, and through 100k for the other runs.*

From 25k to 75k, score changes stay within the noise thresholds for L_align (GM-MASE +0.0148, GM-CRPS −0.0049) but exceed them for the contrastive loss (GM-MASE +0.0453, GM-CRPS +0.0196). At 75k, ratios to the window 1,024 run with the same loss are 0.966 / 0.938 for L_align and 0.846 / 0.830 for the contrastive loss (GM-MASE / GM-CRPS, `results/per_config_75k_run5_run6.txt`). L_align improves long-term MASE (ratio 0.889, lower on 17 of 21 configurations) and medium-term MASE (ratio 0.908, lower on 17 of 21), while short-term MASE increases 2 %. At 75k with `--context 1024`, L_align has ratios of 0.991 GM-MASE and 0.975 GM-CRPS: the longer context provides most of the improvement.

## The contrastive loss runs with a lower weight on SIGReg on e

Through 25k, the 4 / 0.1 / 1 run scores within the noise thresholds of the reference. The 1 / 0.025 / 0.25 run scores within the noise thresholds of the reference at the full context (10k and 25k) and with `--context 1024` (10k). With `--context 1024` at 25k, its GM-CRPS is lower than the reference by 0.0127 (0.5826 against 0.5953). This is more than the noise threshold of 0.0105. Its GM-MASE difference (−0.0080) is within the threshold (`results/timestral_w4096_tau03_cw1/scores.csv`, `results/scores.csv`). The 2 SIGReg terms measure the distance of the patch embeddings e and of the latents h to an isotropic Gaussian.

At 50k, the 1 / 0.025 / 0.25 run diverges. Its full-context GM-MASE is 0.0189 above its 25k score (threshold 0.0186), and its GM-CRPS is 0.0439 above (threshold 0.0105). Its 50k GM-CRPS is 0.0199 above the reference (`results/timestral_w4096_tau03_cw1/stop_50k.md`, `results/scores.csv`).

![](plots/loss_parts_w4096_weights.png)
*Weighted parts of the training loss for the 6 contrastive loss runs (`results/<run>/loss_parts.txt`).*

The 1 / 0.025 / 0.25 run starts at step 0 and uses the loss of the 4 / 0.1 / 1 run divided by 4. The largest relative difference in the contrastive loss of the 2 runs is 1.24e-3 through step 28,670, the last step of the 4 / 0.1 / 1 run (`results/timestral_w4096_tau03_cw1/same_steps_vs_timestral_w4096_tau03_sigrege01.txt`). At 10k and 25k, the score differences (1 / 0.025 / 0.25 minus 4 / 0.1 / 1) stay within the noise thresholds at the full context and with `--context 1024` (`results/timestral_w4096_tau03_cw1/scores.csv`, `results/timestral_w4096_tau03_sigrege01/scores.csv`).

## The pull of the 2 positive pairs on the 1 / 0.025 / 0.25 run

The numerator of the contrastive fraction holds 2 positive pairs: the forecast pair s_f = cos(f_t, h^T_t+1) and the representation pair s_r = cos(h_t, h^T_t), with h^T the teacher latent. The pull on each pair is (1 / tau) × (1 − p) × its share of the numerator, with p the value of the fraction. Thus the ratio of the 2 pulls is e^((s_f − s_r) / tau).

![](plots/pull_cw1.png)
*The cosine, the share of the pull and the gradient norm of each pair, at each save of the 1 / 0.025 / 0.25 run (`results/pull_check/pull_cw1.json`, the same 2 batches of 16 rows).*

From 10k on, the representation pair has a cosine of 0.95 to 0.99 and takes 73 % to 80 % of the pull. The gradient norm of the representation pair on the encoder (the patch embedding and the encoder layers) is 2.1 to 3.3 times the gradient norm of the forecast pair. The forecast cosine falls from 0.55 at 10k to 0.45 at 50k. The mean of p stays below 0.001 at each save: the pull on the positives does not saturate (`results/pull_check/pull_cw1.json`). From 20k on, the gap of the numerator to its maximum (both cosines at 1) splits into 0.39 to 0.44 for the forecast pair and 0.04 to 0.02 for the representation pair (`results/pull_check/split_cw1.json`, 64 rows, and `split_cw1_256.json`, 256 rows).

![](plots/tau_sweep_50k.png)
*The pull as a function of tau, with the cosines of the 50k save kept the same (`results/pull_check/tau_sweep_50k.json`).*

With the cosines of the 50k save kept the same, the forecast pair has the larger encoder gradient norm above tau 2.35. The 1 / 0.025 / 0.25, tau 2.5 run (`timestral_w4096_tau25_cw1`) trained from 2026-12-04, with the command of the 1 / 0.025 / 0.25 run plus `--tau 2.5`. At its 10k stop, its full-context GM-MASE (0.8404) is better than the reference (0.8614, −0.0210, threshold 0.0186). Its 3 other scores are within the noise of the reference and of the 1 / 0.025 / 0.25 run at tau 0.3 (`results/timestral_w4096_tau25_cw1/stop_10k.md`).

At its 25k stop, its full-context GM-MASE (0.8135) is within the noise of the reference and of the 1 / 0.025 / 0.25 run at tau 0.3. Its GM-CRPS (0.5593) is better than both, by 0.0192 and 0.0125 (threshold 0.0105). With `--context 1024`, its GM-CRPS is better than the reference by 0.0131, and its 3 other differences are within the noise (`results/timestral_w4096_tau25_cw1/stop_25k.md`). At 25k, both full-context scores are within the noise of L_align at window 4,096 (+0.0125 / +0.0015, `results/scores.csv`). The GM-MASE of the tau 2.5 run is also within the noise of our best Timestral-5M training (0.7998, +0.0137, `results/timestral_refs.csv`).

At its 50k stop, the run does not diverge: its full-context GM-MASE is 0.0083 above its 25k score (threshold 0.0186). The 1 / 0.025 / 0.25 run at tau 0.3 diverges at 50k (section "The contrastive loss runs with a lower weight on SIGReg on e"). At the full context, its 50k GM-MASE and GM-CRPS are better than the reference and than the 1 / 0.025 / 0.25 run at tau 0.3. With `--context 1024`, its GM-MASE is within the noise of both runs, and its GM-CRPS is better than both (−0.0198 and −0.0305) (`results/timestral_w4096_tau25_cw1/stop_50k.md`). Both full-context scores are within the noise of L_align at window 4,096 at 50k (+0.0075 / +0.0020, `results/scores.csv`).

At its 75k stop, the run diverges. Its full-context GM-MASE is 0.0268 above its 25k score (threshold 0.0186), and its GM-CRPS is 0.0185 above (threshold 0.0105). At the full context, its 75k scores are still better than the reference (−0.0345 GM-MASE, −0.0203 GM-CRPS). With `--context 1024`, its GM-MASE is within the noise of the reference (−0.0170), and its GM-CRPS is better (−0.0130) (`results/timestral_w4096_tau25_cw1/stop_75k.md`). At the full context, its 75k scores are worse than L_align at window 4,096 by more than the noise (+0.0245 GM-MASE, +0.0249 GM-CRPS, `results/scores.csv`).

At 100k, its last stop, its full-context GM-MASE is 0.0355 above its 25k score (threshold 0.0186). The reference has no 100k stop (`results/timestral_w4096_tau25_cw1/stop_100k.md`). The run diverges from 75k on. On the advice of an expert agent (PR comment 7438022801), it stopped right after its 100k save.

The 2 losses files of the tau 2.5 run log the cosine of each pair, on the steps with `mixup_applied == 0`, here in bins of 2,500 steps. The forecast cosine rises to 0.65 (2,500 to 5,000), then falls to 0.42 in the last complete bin (97,500 to 100,000). The representation cosine rises from 0.62 (0 to 2,500) to 0.98 in the same bin (`results/timestral_w4096_tau25_cw1/timestral_w4096_tau25_cw1_losses.csv.gz` and `timestral_w4096_tau25_cw1_r2_losses.csv.gz`). At the 50k save, the tau 0.3 run had a forecast cosine of 0.44 to 0.46 and a representation cosine of 0.99 (`results/pull_check/pull_cw1.json`, 2 batches of 16 rows). The 2 measurements use different rows.

The user, on the tau 0.3 runs (2026-12-04 07:27 UTC): "If it also diverge, then we can try to bring back drop keys." The 1 / 0.025 / 0.25, DropKey 0.7 run (`timestral_w4096_tau03_cw1_dk07`) trained from 2026-12-05, with the command of the 1 / 0.025 / 0.25 run plus `--dropkey 0.7`. The 1 / 0.025 / 0.25 run at tau 0.3 diverges at 50k. At the 10k stop of the DropKey run, its full-context GM-MASE is 0.8521 and its GM-CRPS is 0.5916. Its 4 scores (the full context and `--context 1024`) are within the noise of the reference and of the 1 / 0.025 / 0.25 run (`results/timestral_w4096_tau03_cw1_dk07/stop_10k.md`). Its seed and its data rows are the same as in the 1 / 0.025 / 0.25 run. From step 1 on, the random SIGReg projections and the random sign flips differ from that run, because the code draws the DropKey mask on the GPU before them (`results/timestral_w4096_tau03_cw1_dk07/first_rows_check.txt`).

At its 25k stop, the DropKey run has a full-context GM-MASE of 0.8345 and a GM-CRPS of 0.5762. Both are within the noise of the reference and of the 1 / 0.025 / 0.25 run. With `--context 1024`, its GM-CRPS is worse than the 1 / 0.025 / 0.25 run by 0.0186 (threshold 0.0105). Its 3 other differences are within the noise (`results/timestral_w4096_tau03_cw1_dk07/stop_25k.md`).

At its 50k stop, the DropKey run has a full-context GM-MASE of 0.8290 and a GM-CRPS of 0.5797. 50k is its best stop: its GM-MASE is 0.0055 below its 25k score, so the run does not diverge (threshold 0.0186). At the full context, both scores are better than the reference (−0.0220 GM-MASE, −0.0161 GM-CRPS). Against the 1 / 0.025 / 0.25 run, which diverges at 50k, its GM-MASE is within the noise (−0.0128) and its GM-CRPS is better (−0.0360). With `--context 1024`, its 4 differences are within the noise (`results/timestral_w4096_tau03_cw1_dk07/stop_50k.md`). The user asked for the stop before its 40k save (2026-12-05 21:03 UTC): "Let's stop the drop key now, later if you have comoute you can resume to confirm it diverge." The orchestrator agent let the run train to its 50k save, then stopped it (`results/timestral_w4096_tau03_cw1_dk07/elisa_logs/pull_timestral_w4096_tau03_cw1_dk07.log`).

![](plots/loss_changes.png)
*The weighted parts of the training loss of the 2 tau 2.5 runs, on the steps with no mixup, in bins of 2,500 steps. Top row: the change of each part since the bin 2,500 to 5,000. Bottom row: the rate of this change per 10,000 steps. For the weight-20 run, the negatives part is `gap_negatives`, the negatives term minus the logged floor `l_floor`, so the sum of the parts of this run leaves out 20 × `l_floor`. For the weight-1 run, the negatives part is `l_joint` minus the 2 gaps, and it includes the floor (`results/loss_changes.txt`).*

Between the bin 47,500 to 50,000 and the bin 97,500 to 100,000, the sum of the weighted parts falls by 0.027. The part 0.025 × SIGReg on e gives 0.023 of this fall. The forecast pair gap (`gap_forecast`) rises by 0.003 (`results/loss_changes.txt`). The user: "OK, at tau 2.5 we need the contrastive loss to be 20x bigger I think. So we just redo the same tau 2.5 with a factor 20. That's it." The 20 / 0.025 / 0.25, tau 2.5 run (`timestral_w4096_tau25_cw20`) trained from 2026-12-05 on the code `151f228f`, from step 0. Its command is the command of the tau 2.5 run, with `--contrastive-weight 20` in place of 1. At step 1, its `l_joint`, `sigreg_e`, `sigreg_h` and the 2 cosines are equal to step 1 of the tau 2.5 run (`results/timestral_w4096_tau25_cw20/first_rows_check.txt`). On the steps with no mixup, the bin means of 20 × `l_floor` of this run change from bin to bin between 299.72 and 300.17, with no trend (column `l_floor` of `results/timestral_w4096_tau25_cw20/timestral_w4096_tau25_cw20_losses.csv.gz` and `timestral_w4096_tau25_cw20_r2_losses.csv.gz`, to the last logged step, 145,104).

At its 10k stop, the weight-20 run has a full-context GM-MASE of 0.8266 and a GM-CRPS of 0.5671. Both scores are better than the reference (−0.0348 GM-MASE, −0.0247 GM-CRPS). Against the tau 2.5 run with the weight 1, at 10k, its GM-MASE is within the noise (−0.0138) and its GM-CRPS is better (−0.0220). With `--context 1024`, its GM-CRPS is better than the reference (−0.0157) and than the tau 2.5 run with the weight 1 (−0.0177). Its GM-MASE is within the noise of the 2 runs (`results/timestral_w4096_tau25_cw20/stop_10k.md`). At 10k, the 2 full-context scores are within the noise of L_align at window 4,096 (−0.0021 GM-MASE, −0.0025 GM-CRPS, `results/scores.csv`).

At its 25k stop, the weight-20 run has a full-context GM-MASE of 0.7910 and a GM-CRPS of 0.5480. Both scores are better than the reference (−0.0385 GM-MASE, −0.0305 GM-CRPS) and than the tau 2.5 run with the weight 1 (−0.0225 GM-MASE, −0.0113 GM-CRPS). With `--context 1024`, both scores are better than the reference (−0.0235 GM-MASE, −0.0273 GM-CRPS). With `--context 1024`, against the tau 2.5 run with the weight 1, its GM-MASE is within the noise (−0.0066) and its GM-CRPS is better (−0.0142) (`results/timestral_w4096_tau25_cw20/stop_25k.md`). At 25k, the 2 full-context scores are within the noise of L_align at window 4,096 (−0.0100 GM-MASE, −0.0098 GM-CRPS, `results/scores.csv`) and of our best Timestral-5M training (−0.0088 GM-MASE, +0.0073 GM-CRPS, `results/timestral_refs.csv`). Of the Timestral backbone runs of the report, only the run with no representation pair at 25k (0.5474) has a lower full-context GM-CRPS than this 25k score (`results/scores.csv` and the `scores.csv` of each run folder).

At its 50k stop, the weight-20 run has a full-context GM-MASE of 0.7992 and a GM-CRPS of 0.5579. Its GM-MASE is 0.0082 above its 25k score (threshold 0.0186), so the run does not diverge at 50k. Its GM-CRPS is 0.0099 above its 25k score, within the noise (threshold 0.0105). At the full context, the 2 scores are better than the reference (−0.0518 GM-MASE, −0.0379 GM-CRPS). At the full context, against the tau 2.5 run with the weight 1, its GM-MASE is better (−0.0226) and its GM-CRPS is within the noise (−0.0027) (`results/timestral_w4096_tau25_cw20/stop_50k.md`).

With `--context 1024`, the 2 scores of the weight-20 run at 50k are better than the reference (−0.0314 GM-MASE, −0.0276 GM-CRPS). With `--context 1024`, against the tau 2.5 run with the weight 1, its GM-MASE is better (−0.0198) and its GM-CRPS is within the noise (−0.0078) (`results/timestral_w4096_tau25_cw20/stop_50k.md`). At 50k, the 2 full-context scores are within the noise of L_align at window 4,096 (−0.0151 GM-MASE, −0.0007 GM-CRPS, `results/scores.csv`). Against our best Timestral-5M training (0.7998 / 0.5407, `results/timestral_refs.csv`), its GM-MASE is within the noise (−0.0006) and its GM-CRPS is worse (+0.0172).

At 50k, the full-context GM-MASE of the weight-20 run is the lowest of all the Timestral backbone runs of the report at that stop. At 50k, the run with no representation pair has the lowest full-context GM-CRPS, 0.5490 (`results/scores.csv` and the `scores.csv` of each run folder). Between the bin 2,500 to 5,000 and the bin 47,500 to 50,000, the unweighted forecast pair gap (`gap_forecast`) of the weight-20 run rises by 0.020, and the gap of the weight-1 run rises by 0.037. Each rise is a weighted change in `results/loss_changes.txt` divided by the weight of the run, on the steps with no mixup.

At its 75k stop, the weight-20 run has a full-context GM-MASE of 0.7880 and a GM-CRPS of 0.5602. 75k is its best stop on GM-MASE: its GM-MASE is 0.0030 below its 25k score (0.7910), so the run does not diverge at 75k. But its GM-CRPS is 0.0122 above its 25k score (0.5480), more than the noise threshold (0.0105). At the full context, both scores are better than the reference (−0.0868 GM-MASE, −0.0379 GM-CRPS) and than the tau 2.5 run with the weight 1 (−0.0523 GM-MASE, −0.0176 GM-CRPS) (`results/timestral_w4096_tau25_cw20/stop_75k.md`).

With `--context 1024`, both scores of the weight-20 run at 75k are better than the reference (−0.0494 GM-MASE, −0.0271 GM-CRPS) and than the tau 2.5 run with the weight 1 (−0.0324 GM-MASE, −0.0141 GM-CRPS) (`results/timestral_w4096_tau25_cw20/stop_75k.md`).

At 75k, the weight-20 run has a better full-context GM-MASE than L_align at window 4,096 (−0.0278) and a GM-CRPS within the noise (+0.0073, L_align: 0.8158 / 0.5529, `results/scores.csv`). Against our best Timestral-5M training (0.7998 / 0.5407, `results/timestral_refs.csv`), its GM-MASE is within the noise (−0.0118) and its GM-CRPS is worse (+0.0195). Its 75k full-context GM-MASE is the lowest of all the Timestral backbone runs of the report, at any stop. At 75k, the L_align run with covariates, L_rep weight 1 and a constant positive has the lowest full-context GM-CRPS (0.5484) of all the Timestral backbone runs of the report at that stop. The 25k GM-CRPS of the run with no representation pair (0.5474) is the lowest at any stop.

The unweighted forecast pair gap (`gap_forecast`) of the weight-20 run rises by 0.001 between the bin 47,500 to 50,000 and the bin 72,500 to 75,000, and the gap of the weight-1 run rises by 0.002 in the same bins. Between the bin 72,500 to 75,000 and the bin 97,500 to 100,000, the gap of the weight-20 run rises by 0.0009, and the gap of the weight-1 run rises by 0.0008. Between the bin 97,500 to 100,000 and the bin 122,500 to 125,000, the gap of the weight-20 run rises from 0.0860 to 0.0864. Source: for each run, the losses CSV up to the first step of its `_r2_` file, then the `_r2_` file, on the steps with no mixup.

At its 100k stop, the weight-20 run has a full-context GM-MASE of 0.7981 and a GM-CRPS of 0.5565. Its GM-MASE is 0.0101 above its best stop (75k, 0.7880), within the noise threshold (0.0186), so the run does not diverge at 100k. Its GM-CRPS is 0.0085 above its 25k score (0.5480), within the threshold (0.0105). At the full context, both scores are better than the tau 2.5 run with the weight 1 at 100k (−0.0509 GM-MASE, −0.0240 GM-CRPS). With `--context 1024` (0.8416 / 0.5802), both scores are also better than that run (−0.0379 GM-MASE, −0.0319 GM-CRPS). The reference and L_align at window 4,096 have no 100k stop (`results/timestral_w4096_tau25_cw20/stop_100k.md`).

At 100k, the full-context GM-MASE of the weight-20 run is the lowest of all the Timestral backbone runs with a 100k stop. The run with no representation pair has a lower full-context GM-CRPS (0.5553) than the weight-20 run (`results/scores.csv` and the `scores.csv` of each run folder). Against our best Timestral-5M training (0.7998 / 0.5407, `results/timestral_refs.csv`), the 100k GM-MASE of the weight-20 run is within the noise (−0.0017), and its GM-CRPS is worse (+0.0158).

At its 125k stop, the weight-20 run has a full-context GM-MASE of 0.8116 and a GM-CRPS of 0.5873. Its GM-MASE is 0.0236 above its best stop (75k, 0.7880), more than the noise threshold (0.0186), so the run diverges at 125k. Its GM-CRPS is 0.0393 above its 25k score (0.5480), more than the threshold (0.0105) (`results/timestral_w4096_tau25_cw20/stop_125k.md`). With `--context 1024`, its scores are 0.8398 GM-MASE and 0.5993 GM-CRPS. Of the other Timestral backbone runs of the report, only the weight-100 run, the matched run and the run with no representation pair have a 125k stop.

The divergence test compares the run with its own best stop. Against our best Timestral-5M training (0.7998 / 0.5407, `results/timestral_refs.csv`), the 125k GM-MASE of the weight-20 run is within the noise (+0.0118), and its GM-CRPS is worse (+0.0466). Against its 75k stop, its short-term GM-MASE rises by 0.0052, its medium-term GM-MASE by 0.0531 and its long-term GM-MASE by 0.0467 (`results/timestral_w4096_tau25_cw20/scores.csv`, the columns `short_gm_mase`, `medium_gm_mase` and `long_gm_mase`).

After the 125k stop, the orchestrator agent stopped the weight-20 run right after its 145k save (`results/timestral_w4096_tau25_cw20/elisa_logs/stop_trainer_timestral_w4096_tau25_cw20.log`, 2026-12-07 05:23 UTC). The order of the user for the next run (2026-12-06 17:44 UTC): "If it diverge you keep the box and rerun the same without the Ema, OK?" and "I mean without the teacher schedule." The first run after the divergence kept the teacher with a constant momentum (`--ema-schedule constant`): a wrong reading of this order. The user (2026-12-07 13:30 UTC): "we said no teacher." On 2026-12-07, the run with no teacher (`--ema-tau 0`) replaced the constant teacher momentum run on the same server (`results/timestral_w4096_tau25_cw20_ema0/run.env`, `results/timestral_w4096_tau25_cw20_ema0/elisa_logs/start_timestral_w4096_tau25_cw20_ema0.log`).

The constant teacher momentum run (`timestral_w4096_tau25_cw20_ema_const`) keeps its teacher momentum at 0.99995 at each logged step, to step 53,508 (the column `ema_tau` of `results/timestral_w4096_tau25_cw20_ema_const/timestral_w4096_tau25_cw20_ema_const_losses.csv.gz`). At step 1, its losses are equal to step 1 of the weight-20 run (`results/timestral_w4096_tau25_cw20_ema_const/first_rows_check.txt`). At its 10k stop, its full-context GM-MASE is 0.8256 and its GM-CRPS is 0.5669. Both differences to the weight-20 run at 10k are within the noise (−0.0010 GM-MASE, −0.0002 GM-CRPS). With `--context 1024`, its scores are 0.8617 GM-MASE and 0.5886 GM-CRPS. Both differences to the weight-20 run at 10k with `--context 1024` are within the noise (+0.0001 GM-MASE, −0.0005 GM-CRPS) (`results/timestral_w4096_tau25_cw20_ema_const/stop_10k.md`, `results/timestral_w4096_tau25_cw20_ema_const/scores.csv`).

At its 25k stop, the constant teacher momentum run has a full-context GM-MASE of 0.7946 and a GM-CRPS of 0.5486. Both differences to the weight-20 run at 25k are within the noise (+0.0036 GM-MASE, +0.0006 GM-CRPS). With `--context 1024`, its scores are 0.8345 GM-MASE and 0.5737 GM-CRPS. Both differences to the weight-20 run at 25k with `--context 1024` are within the noise (+0.0012 GM-MASE, +0.0057 GM-CRPS) (`results/timestral_w4096_tau25_cw20_ema_const/stop_25k.md`, `results/timestral_w4096_tau25_cw20_ema_const/scores.csv`).

The constant teacher momentum run stopped at 13:48 UTC at step 53,508, after the S3 check of its 50k save (`results/timestral_w4096_tau25_cw20_ema_const/elisa_logs/stop_trainer_timestral_w4096_tau25_cw20_ema_const.log`, `results/timestral_w4096_tau25_cw20_ema_const/s3_pair_check_50k.txt`). The user, on the plan to stop the run right after its 55k save (2026-12-07 13:47:14 UTC): "Why 55? 50 isn't enough ?"

At its 50k stop, the constant teacher momentum run has a full-context GM-MASE of 0.8030 and a GM-CRPS of 0.5570. Both differences to the weight-20 run at 50k are within the noise (+0.0038 GM-MASE, −0.0009 GM-CRPS). Its 50k GM-MASE is 0.0084 above its best earlier stop (25k), within the noise threshold (0.0186), so the run does not diverge at 50k. With `--context 1024`, its scores are 0.8423 GM-MASE and 0.5797 GM-CRPS. Both differences to the weight-20 run at 50k with `--context 1024` are within the noise (+0.0048 GM-MASE, +0.0018 GM-CRPS) (`results/timestral_w4096_tau25_cw20_ema_const/stop_50k.md`, `results/timestral_w4096_tau25_cw20_ema_const/scores.csv`).

The no-teacher run (`timestral_w4096_tau25_cw20_ema0`) uses the command of the weight-20 run plus `--ema-tau 0`, on the code `f12494bc`, from step 0 on cf-513f. After each step, the teacher takes the student weights. The run started at 13:49 UTC, then again from step 0 at 14:00 UTC with the second Hugging Face read token (`results/timestral_w4096_tau25_cw20_ema0/elisa_logs/start_timestral_w4096_tau25_cw20_ema0_oldtoken.log` and `start_timestral_w4096_tau25_cw20_ema0.log`). `ema_tau` is 0 at each checked step. At step 1, only `ema_tau` differs from the weight-20 run (`results/timestral_w4096_tau25_cw20_ema0/first_rows_check.txt`).

The user, typed in another session and relayed word for word (2026-12-07 13:37:32 UTC): "in parallel I want you to retry the tau 2.5 with EMA, but using a multiplicative factor of 100 instead of 40. Right? One more machine". No run of the report has the weight 40. The orchestrator agent read this order as the weight 100 in place of the weight 20 (`results/timestral_w4096_tau25_cw100/run.env`). The user (2026-12-07 13:48:45 UTC): "Your factor-100 run => Thats an extra run to run in parallel on an other machine. Thanks." The weight-100 run (`timestral_w4096_tau25_cw100`) uses the command of the weight-20 run with `--contrastive-weight 100` and the teacher ramp, on the code `f12494bc`, from step 0 at 14:52 UTC on a second server, cf-513i (`results/timestral_w4096_tau25_cw100/elisa_logs/start_timestral_w4096_tau25_cw100.log`). At step 1, its `l_joint` and its 2 SIGReg values are equal to the weight-20 run (`results/timestral_w4096_tau25_cw100/first_rows_check.txt`).

The user, on a divergence of the 2 new runs (2026-12-07 13:56:18 UTC): "If the factor-100 run also diverge like before, you can stop autonomously. If the ema 0 also diverge, you can also stop autonomously. Like you did very well before."

At its 10k stop, the no-teacher run has a full-context GM-MASE of 1.4902 and a GM-CRPS of 1.0542. With `--context 1024`, its scores are 1.4354 GM-MASE and 0.9985 GM-CRPS. These 4 scores are worse than the 4 scores of each other run of the report at 10k (`results/timestral_w4096_tau25_cw20_ema0/scores.csv`, `results/scores.csv` and the `scores.csv` of each run folder). The head of its 10k stop ends its training at a loss of 0.2427, against 0.1778 for the head of the constant teacher momentum run and 0.1779 for the head of the weight-20 run. The head log has no NaN or Inf lines. On the steps 9,001 to 10,000, the mean cosine of its representation pair (`cos_latent`) is 0.9994, and the mean gap of this pair (`gap_latent`) is 0.0001 (the weight-20 run: 0.9594 and 0.0084). On the same steps, its mean `cos_forecast` is 0.6706 (the weight-20 run: 0.6467) (`results/timestral_w4096_tau25_cw20_ema0/check_10k.txt`).

At its 10k stop, the weight-100 run has a full-context GM-MASE of 0.8371 and a GM-CRPS of 0.5776. Against the weight-20 run at 10k, its GM-MASE is +0.0105, within the noise, and its GM-CRPS is +0.0105, equal to the noise threshold (0.0105) at 4 decimals. With `--context 1024`, its scores are 0.8750 GM-MASE and 0.6012 GM-CRPS. Against the weight-20 run at 10k with `--context 1024`, its GM-MASE is +0.0134, within the noise, and its GM-CRPS is +0.0121, worse beyond the noise (`results/timestral_w4096_tau25_cw100/stop_10k.md`).

At its 25k stop, the no-teacher run has a full-context GM-MASE of 1.6220 and a GM-CRPS of 1.1157, higher than its 10k scores (1.4902 and 1.0542). With `--context 1024`, its scores are 1.4830 GM-MASE and 1.0111 GM-CRPS (at 10k: 1.4354 and 0.9985). These 4 scores are worse than the 25k scores of the weight-20 run, of the constant teacher momentum run and of the reference (`results/timestral_w4096_tau25_cw20_ema0/stop_25k.md`, `results/timestral_w4096_tau25_cw20_ema0/scores.csv`). The head of its 25k stop ends its training at a loss of 0.2506, against 0.1734 for the constant teacher momentum run and 0.1735 for the weight-20 run. On the steps 24,001 to 25,000, its mean contrastive loss (`l_joint`) is 14.9135, against 14.9475 for the weight-20 run, and its mean `cos_forecast` is 0.7563, against 0.5701 (`results/timestral_w4096_tau25_cw20_ema0/check_25k.txt`). Thus its contrastive loss is lower and its scores are worse.

The orchestrator agent stopped the no-teacher run at step 43,111, at 21:50 UTC on 2026-12-07, on the advice of an expert agent (PR comment 7497181953): the 4 scores of the run at 25k are worse than at 10k (`results/timestral_w4096_tau25_cw20_ema0/elisa_logs/stop_trainer_timestral_w4096_tau25_cw20_ema0.log`). Its 40k save pair (the backbone and the optimizer states) is complete in S3 as the resume point (`results/timestral_w4096_tau25_cw20_ema0/s3_pair_check_40k.txt`).

At its 25k stop, the weight-100 run has a full-context GM-MASE of 0.8169 and a GM-CRPS of 0.5630, lower than its 10k scores (0.8371 and 0.5776). Against the weight-20 run at 25k, its GM-MASE is +0.0259 and its GM-CRPS is +0.0150, both worse beyond the noise. With `--context 1024`, its scores are 0.8416 GM-MASE and 0.5769 GM-CRPS. Against the weight-20 run at 25k with `--context 1024`, its GM-MASE is +0.0083 and its GM-CRPS is +0.0089, both within the noise (`results/timestral_w4096_tau25_cw100/stop_25k.md`, `results/timestral_w4096_tau25_cw100/scores.csv`).

At its 50k stop, the weight-100 run has a full-context GM-MASE of 0.8162 and a GM-CRPS of 0.5620, lower than its 25k scores (0.8169 and 0.5630). 50k is its best stop: its GM-MASE is 0.0007 below its 25k score, so the run does not diverge at 50k (threshold 0.0186). Against the weight-20 run at 50k, its GM-MASE is +0.0170 and its GM-CRPS is +0.0041, both within the noise. With `--context 1024`, its scores are 0.8466 GM-MASE and 0.5809 GM-CRPS. Against the weight-20 run at 50k with `--context 1024`, its GM-MASE is +0.0091 and its GM-CRPS is +0.0030, both within the noise (`results/timestral_w4096_tau25_cw100/stop_50k.md`, `results/timestral_w4096_tau25_cw100/scores.csv`).

At its 75k stop, the weight-100 run has a full-context GM-MASE of 0.8221 and a GM-CRPS of 0.5687. Its GM-MASE is 0.0059 above its best stop (50k, 0.8162), within the noise threshold (0.0186), so the run does not diverge at 75k. Against the weight-20 run at 75k, its GM-MASE is +0.0341, worse beyond the noise, and its GM-CRPS is +0.0085, within the noise. With `--context 1024`, its scores are 0.8501 GM-MASE and 0.5836 GM-CRPS. Against the weight-20 run at 75k with `--context 1024`, its GM-MASE is +0.0158 and its GM-CRPS is +0.0011, both within the noise (`results/timestral_w4096_tau25_cw100/stop_75k.md`, `results/timestral_w4096_tau25_cw100/scores.csv`).

At its 100k stop, the weight-100 run has a full-context GM-MASE of 0.8088 and a GM-CRPS of 0.5626. 100k is its best stop by GM-MASE: its GM-MASE is 0.0074 below its 50k score (0.8162), so the run does not diverge at 100k (threshold 0.0186). Against the weight-20 run at 100k, its GM-MASE is +0.0107 and its GM-CRPS is +0.0061, both within the noise. With `--context 1024`, its scores are 0.8362 GM-MASE and 0.5740 GM-CRPS. Against the weight-20 run at 100k with `--context 1024`, its GM-MASE is −0.0054 and its GM-CRPS is −0.0062, both within the noise. The reference has no 100k stop (`results/timestral_w4096_tau25_cw100/stop_100k.md`, `results/timestral_w4096_tau25_cw100/scores.csv`).

At its 125k stop, the weight-100 run has a full-context GM-MASE of 0.8116 and a GM-CRPS of 0.5671. Its GM-MASE is 0.0028 above its best stop by GM-MASE (100k, 0.8088), within the noise threshold (0.0186), so the run does not diverge at 125k. Against the weight-20 run at 125k, the stop where that run diverges, its GM-MASE is the same at 4 decimals and its GM-CRPS is −0.0202, better beyond the noise. With `--context 1024`, its scores are 0.8342 GM-MASE and 0.5835 GM-CRPS. Against the weight-20 run at 125k with `--context 1024`, its GM-MASE is −0.0056, within the noise, and its GM-CRPS is −0.0158, better beyond the noise. The reference has no 125k stop (`results/timestral_w4096_tau25_cw100/stop_125k.md`, `results/timestral_w4096_tau25_cw100/scores.csv`).

The weight-100 run stopped at step 145,140 on 2026-12-08 at 14:10 UTC, right after its 145k save, on the order of the user (13:16:36 UTC): "Yeh you can add a different loss mode so that we have the proper pairing of negative. Both as many from each side (the forecast vs representation side). Then stop and rerun the model with coefficient 20 and ema with this setup." Its 145k save pair (the backbone and the optimizer states) is complete in S3 as the resume point (`results/timestral_w4096_tau25_cw100/elisa_logs/stop_trainer_timestral_w4096_tau25_cw100.log`, `results/timestral_w4096_tau25_cw100/s3_pair_check_145k.txt`).

## The weight-20 run with matched negatives

The denominator of the contrastive fraction pools the negatives of 2 anchors. The forecast anchor f_t has 2 families of negatives: the next forecasts (`forecasts`) and the other rows of the batch at the same time (`rows`). The representation anchor h_t has 3 families: the other channels (`channels`), the other times of its series (`times`) and the other series (`series`). On a batch of 256 rows of 4,096 values, the f side has `k_f` = 40,686 negatives and the h side has `k_h` = 10,048,092. Thus the f side has 0.4 % of the pooled negatives. The f part of the negatives term, `negatives_f`, is 0.057, against 15.08 for the full term (`l_floor` + `gap_negatives`). With `matched` on the same batch, `k_f` = `k_h` = 10,048,092, and `negatives_f` is 7.487 against `negatives_h` 8.238 (`results/matched_negatives/checks.txt`).

The user (2026-12-08 13:13:46 UTC): "So I think for each <h,h> pair of negative  we should have the <f,h> pair matching." The user (13:16:59 UTC): "And when you count negative, split the negative count into the f negative and the h negatives. Thanks."

The mode `--forecast-negatives matched` (code `656ccc9d`) gives f_t the negatives of h_t+1: for each negative pair (h_t+1, h^T_x) of the h side, the fraction gets the pair (f_t, h^T_x). Thus f_t gets the families `channels`, `times` and `series` of h_t+1. These negatives leave out h^T_t+1, the positive of f_t, and include h^T_t. The f side then has no `forecasts` and no `rows` family. The 2 sides have as many negatives, except at the left padding. The numerator does not change. The default `forecasts-rows` (`paper` in the code of the runs) keeps its numbers bit for bit (`results/matched_negatives/default_bits.txt`).

On an RTX 4090, a step takes 0.587 s with `matched` and 0.471 s with `forecasts-rows` (+25 %), and `matched` uses 178 MiB more GPU memory (`results/matched_negatives/checks.txt`). On cf-513i, the matched run makes 1.91 steps/s in its first 10 minutes, against 2.35 steps/s for the weight-100 run on the same server (`results/timestral_w4096_tau25_cw20_matched/elisa_logs/speed_first10min_timestral_w4096_tau25_cw20_matched.log`, `results/timestral_w4096_tau25_cw100/elisa_logs/speed_first10min_timestral_w4096_tau25_cw100.log`).

The run `timestral_w4096_tau25_cw20_matched` uses the command of the weight-20 run (the teacher ramp) plus `--forecast-negatives matched`, on the code `3ca9ebd8`, from step 0 at 14:13:59 UTC on 2026-12-08 on cf-513i (`results/timestral_w4096_tau25_cw20_matched/run.env`, `results/timestral_w4096_tau25_cw20_matched/first_rows_check.txt`). Over its first 1,029 logged steps, `k_f` equals `k_h` at each step, and `negatives_f` + `negatives_h` equals `l_floor` + `gap_negatives` (largest difference 3.8e-06). At step 1, its `l_floor` is 0.6892 above the `l_floor` of the weight-20 run (log 2 = 0.6931), because the pooled count K is 2 times larger. Thus its contrastive loss is not comparable with the contrastive loss of the other runs (`results/timestral_w4096_tau25_cw20_matched/first_rows_check.txt`).

At its 10k stop, the matched run has a full-context GM-MASE of 0.8342 and a GM-CRPS of 0.5664. Against the weight-20 run at 10k, its GM-MASE is +0.0076 and its GM-CRPS is −0.0007, both within the noise. With `--context 1024`, its scores are 0.8611 GM-MASE and 0.5905 GM-CRPS. Against the weight-20 run at 10k with `--context 1024`, its GM-MASE is −0.0005 and its GM-CRPS is +0.0014, both within the noise (`results/timestral_w4096_tau25_cw20_matched/stop_10k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 25k stop, the matched run has a full-context GM-MASE of 0.8001 and a GM-CRPS of 0.5525, lower than its 10k scores (0.8342 and 0.5664). Against the weight-20 run at 25k, its GM-MASE is +0.0091 and its GM-CRPS is +0.0045, both within the noise. With `--context 1024`, its scores are 0.8326 GM-MASE and 0.5719 GM-CRPS. Against the weight-20 run at 25k with `--context 1024`, its GM-MASE is −0.0007 and its GM-CRPS is +0.0039, both within the noise (`results/timestral_w4096_tau25_cw20_matched/stop_25k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 50k stop, the matched run has a full-context GM-MASE of 0.8184 and a GM-CRPS of 0.5700, higher than its 25k scores (0.8001 and 0.5525). Its GM-MASE is 0.0183 above its best stop (25k, 0.8001), within the noise threshold (0.0186), so the run does not diverge at 50k. Its GM-CRPS is 0.0175 above its 25k score, more than the threshold (0.0105). Against the weight-20 run at 50k, its GM-MASE is +0.0192 and its GM-CRPS is +0.0121, both worse beyond the noise. With `--context 1024`, its scores are 0.8480 GM-MASE and 0.5849 GM-CRPS. Against the weight-20 run at 50k with `--context 1024`, its GM-MASE is +0.0105 and its GM-CRPS is +0.0070, both within the noise (`results/timestral_w4096_tau25_cw20_matched/stop_50k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 75k stop, the matched run has a full-context GM-MASE of 0.8140 and a GM-CRPS of 0.5624, lower than its 50k scores (0.8184 and 0.5700), both within the noise. Its GM-MASE is 0.0139 above its best stop (25k, 0.8001), within the noise threshold (0.0186), so the run does not diverge at 75k. Against the weight-20 run at 75k, its GM-MASE is +0.0260, worse beyond the noise, and its GM-CRPS is +0.0022, within the noise. With `--context 1024`, its scores are 0.8471 GM-MASE and 0.5803 GM-CRPS. Against the weight-20 run at 75k with `--context 1024`, its GM-MASE is +0.0128 and its GM-CRPS is −0.0022, both within the noise (`results/timestral_w4096_tau25_cw20_matched/stop_75k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 100k stop, the matched run has a full-context GM-MASE of 0.8163 and a GM-CRPS of 0.5606. The differences to its 75k scores (0.8140 and 0.5624) are +0.0023 and −0.0018, both within the noise. Its GM-MASE is 0.0162 above its best stop (25k, 0.8001), within the noise threshold (0.0186), so the run does not diverge at 100k. Against the weight-20 run at 100k, its GM-MASE is +0.0182 and its GM-CRPS is +0.0041, both within the noise. With `--context 1024` (0.8431 / 0.5828), its GM-MASE is +0.0015 and its GM-CRPS is +0.0026 against the weight-20 run at 100k, both within the noise. The reference has no 100k stop (`results/timestral_w4096_tau25_cw20_matched/stop_100k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 125k stop, the matched run has a full-context GM-MASE of 0.8282 and a GM-CRPS of 0.5641. The differences to its 100k scores (0.8163 and 0.5606) are +0.0119 and +0.0035, both within the noise. Its GM-MASE is 0.0281 above its best stop (25k, 0.8001), more than the noise threshold (0.0186), so the run diverges at 125k, the stop where the weight-20 run diverges. Against the weight-20 run at 125k, its GM-MASE is +0.0166, within the noise, and its GM-CRPS is −0.0232, better beyond the noise. With `--context 1024`, its scores are 0.8499 GM-MASE and 0.5875 GM-CRPS. Against the weight-20 run at 125k with `--context 1024`, its GM-MASE is +0.0101, within the noise, and its GM-CRPS is −0.0118, better beyond the noise. The reference has no 125k stop (`results/timestral_w4096_tau25_cw20_matched/stop_125k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`).

At its 150k stop, the matched run has a full-context GM-MASE of 0.8159 and a GM-CRPS of 0.5631. The differences to its 125k scores (0.8282 and 0.5641) are −0.0123 and −0.0010, both within the noise. Its GM-MASE is 0.0158 above its best stop (25k, 0.8001), within the noise threshold (0.0186), so the test finds no divergence at 150k. With `--context 1024`, its scores are 0.8457 GM-MASE and 0.5784 GM-CRPS. The differences to its 125k scores with `--context 1024` (0.8499 and 0.5875) are −0.0042 and −0.0091, both within the noise. The run with no representation pair is the only other run of the report with a 150k stop: the reference has none, and the weight-20 and weight-100 runs stopped right after their 145k saves (`results/timestral_w4096_tau25_cw20_matched/stop_150k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`, `results/timestral_w4096_tau25_cw20_matched_norep/stop_150k.md`, `results/timestral_w4096_tau25_cw20/elisa_logs/stop_trainer_timestral_w4096_tau25_cw20.log`, `results/timestral_w4096_tau25_cw100/elisa_logs/stop_trainer_timestral_w4096_tau25_cw100.log`).

At its 166k stop, the matched run has a full-context GM-MASE of 0.8217 and a GM-CRPS of 0.5683. The differences to its 150k scores (0.8159 and 0.5631) are +0.0058 and +0.0052, both within the noise. Its GM-MASE is 0.0216 above its best stop (25k, 0.8001), more than the noise threshold (0.0186), so the run diverges at 166k. With `--context 1024`, its scores are 0.8487 GM-MASE and 0.5866 GM-CRPS. The differences to its 150k scores with `--context 1024` (0.8457 and 0.5784) are +0.0030 and +0.0082, both within the noise. The run with no representation pair is the only other run of the report with a 166k stop. The training ended at step 166,000, its last step. S3 holds the 52 files that the S3 check covers, and the 2 final files that train.py writes at the end of the training (`results/timestral_w4096_tau25_cw20_matched/stop_166k.md`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`, `results/timestral_w4096_tau25_cw20_matched/final_files_check.txt`, `results/timestral_w4096_tau25_cw20_matched/s3_complete_check.txt`, `results/timestral_w4096_tau25_cw20_matched_norep/stop_166k.md`).

## The weight-20 run with matched negatives and no representation pair

The user (2026-12-09 14:06:36 UTC): "lets try without the positive of the representation (ema) term, ok?" The user (2026-12-09 14:11:55 UTC): "So full autonomy to redo this last nice run but without the representation positif. thanks."

The run `timestral_w4096_tau25_cw20_matched_norep` uses the command of the matched run plus `--representation-pair false` (code `7b60af6a`): only the forecast pair stays in the numerator of the fraction, and the h-side negatives stay. Its control is the matched run.

The reason, from the 2 answers of an expert agent (PR comments 7552197128 and 7553307363): the 2 pairs share one numerator, the representation pair (cosine 0.9955) takes 55 % of the pull, and without it the forecast pair gets all of the pull, 2.2 times its share with the representation pair.

The gradient check of the expert agent runs on the 100k save of the matched run (`scripts/pull_check_matched.py`, `results/pull_check/pull_matched_100k.json`, `pull_matched_100k_rows32.json`, `pull_matched_100k_rows64.json`). On the forecaster weights, the push of the f-side negatives is 46 %, 45 % and 33 % of the pull of the forecast pair with 16, 32 and 64 rows. With the default negatives (the 100k save of the weight-20 run), it is 0.6 % with 16 rows. The training uses 256 rows.

The run started on 2026-12-09 at 14:41:01 UTC, from step 0, on cf-513j (an RTX 4090), on the code `3ca9ebd8`, at 1.66 to 1.67 steps/s in its first 10 minutes (`results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/speed_first10min_timestral_w4096_tau25_cw20_matched_norep.log`). At step 1, its `l_floor` is 0.6931 (log 2) above the control, and its `gap_latent` is 0 (`results/timestral_w4096_tau25_cw20_matched_norep/first_rows_check.txt`). The SIGReg values of step 1 differ from the control, because the CUDA random draws of one seed differ between the RTX 4090 and the RTX 5090 (`results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/rng_check_cf-513i_cf-513j.log`).

Over steps 901 to 1,000, its mean `cos_latent` is 0.25 (the control: 0.85) and its mean `cos_forecast` is 0.62 (the control: 0.39) (`results/timestral_w4096_tau25_cw20_matched_norep/alarm_cos_latent.txt`). The run then continued to its last step, 166,000 (`results/timestral_w4096_tau25_cw20_matched_norep/final_files_check.txt`).

At its 10k stop, the run with no representation pair has a full-context GM-MASE of 0.8246 and a GM-CRPS of 0.5690. Against the control at 10k, its GM-MASE is −0.0096 and its GM-CRPS is +0.0026, both within the noise. With `--context 1024`, its scores are 0.8508 GM-MASE and 0.5867 GM-CRPS. Against the control at 10k with `--context 1024`, its GM-MASE is −0.0103 and its GM-CRPS is −0.0038, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_10k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 15,001 to 20,000, its mean SIGReg on h is 0.084, against 0.368 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/loss_parts_vs_timestral_w4096_tau25_cw20_matched.txt`).

At its 25k stop, the run with no representation pair has a full-context GM-MASE of 0.7890 and a GM-CRPS of 0.5474, lower than its 10k scores (0.8246 and 0.5690). Against the control at 25k, its GM-MASE is −0.0111 and its GM-CRPS is −0.0051, both within the noise. With `--context 1024`, its scores are 0.8276 GM-MASE and 0.5732 GM-CRPS. Against the control at 25k with `--context 1024`, its GM-MASE is −0.0050 and its GM-CRPS is +0.0013, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_25k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 20,001 to 25,000, its mean `cos_latent` is 0.62, against 0.99 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/timestral_w4096_tau25_cw20_matched_norep_losses.csv.gz`, `results/timestral_w4096_tau25_cw20_matched/timestral_w4096_tau25_cw20_matched_losses.csv.gz`).

At its 50k stop, the run with no representation pair has a full-context GM-MASE of 0.8055 and a GM-CRPS of 0.5490. Its GM-MASE is 0.0165 above its 25k score (0.7890), which is its best stop. This is within the noise threshold (0.0186), so the test finds no divergence at 50k. Its GM-CRPS is 0.0016 above its 25k score (0.5474), within the noise. Against the control at 50k, its GM-MASE is −0.0129, within the noise, and its GM-CRPS is −0.0210, better beyond the noise. With `--context 1024`, its scores are 0.8300 GM-MASE and 0.5670 GM-CRPS. Against the control at 50k with `--context 1024`, its GM-MASE is −0.0180, within the noise, and its GM-CRPS is −0.0179, better beyond the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_50k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 45,001 to 50,000 (all rows, with and without mixup), its mean `cos_latent` is 0.68, against 0.99 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_50k.txt`).

At its 75k stop, the run with no representation pair has a full-context GM-MASE of 0.7991 and a GM-CRPS of 0.5518. The differences to its 50k scores (0.8055 and 0.5490) are −0.0064 and +0.0028, both within the noise. Its GM-MASE is 0.0101 above its 25k score (0.7890), which is its best stop. This is within the noise threshold (0.0186), so the test finds no divergence at 75k. Against the control at 75k, its GM-MASE is −0.0149, within the noise, and its GM-CRPS is −0.0106, better beyond the noise. With `--context 1024`, its scores are 0.8338 GM-MASE and 0.5804 GM-CRPS. Against the control at 75k with `--context 1024`, its GM-MASE is −0.0133 and its GM-CRPS is +0.0001, both within the noise. Against its 50k scores with `--context 1024` (0.8300 and 0.5670), its GM-CRPS is +0.0134, worse beyond the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_75k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 70,001 to 75,000 (all rows, with and without mixup), its mean `cos_latent` is 0.78, against 0.99 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_75k.txt`).

At its 100k stop, the run with no representation pair has a full-context GM-MASE of 0.8063 and a GM-CRPS of 0.5553. The differences to its 75k scores (0.7991 and 0.5518) are +0.0072 and +0.0035, both within the noise. Its GM-MASE is 0.0173 above its 25k score (0.7890), which is its best stop. This is within the noise threshold (0.0186), so the test finds no divergence at 100k. Against the control at 100k, its GM-MASE is −0.0100 and its GM-CRPS is −0.0053, both within the noise. With `--context 1024`, its scores are 0.8426 GM-MASE and 0.5760 GM-CRPS. Against the control at 100k with `--context 1024`, its GM-MASE is −0.0005 and its GM-CRPS is −0.0068, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_100k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 95,001 to 100,000 (all rows, with and without mixup), its mean `cos_latent` is 0.82, against 0.995 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_100k.txt`).

At its 125k stop, the run with no representation pair has a full-context GM-MASE of 0.8069 and a GM-CRPS of 0.5527. The differences to its 100k scores (0.8063 and 0.5553) are +0.0006 and −0.0026, both within the noise. Its GM-MASE is 0.0179 above its 25k score (0.7890), which is its best stop. This is within the noise threshold (0.0186), so the test finds no divergence at 125k. Against the control at 125k, its GM-MASE is −0.0213 and its GM-CRPS is −0.0114, both better beyond the noise. With `--context 1024`, its scores are 0.8336 GM-MASE and 0.5718 GM-CRPS. Against the control at 125k with `--context 1024`, its GM-MASE is −0.0163, within the noise, and its GM-CRPS is −0.0157, better beyond the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_125k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 120,001 to 125,000 (all rows, with and without mixup), its mean `cos_latent` is 0.83, against 0.996 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_125k.txt`).

At its 150k stop, the run with no representation pair has a full-context GM-MASE of 0.8090 and a GM-CRPS of 0.5588. The differences to its 125k scores (0.8069 and 0.5527) are +0.0021 and +0.0061, both within the noise. Its GM-MASE is 0.0200 above its best stop (25k, 0.7890), more than the noise threshold (0.0186), so the test finds a divergence at 150k. Against the control at 150k, its GM-MASE is −0.0069 and its GM-CRPS is −0.0043, both within the noise. With `--context 1024`, its scores are 0.8320 GM-MASE and 0.5809 GM-CRPS. Against the control at 150k with `--context 1024`, its GM-MASE is −0.0137 and its GM-CRPS is +0.0025, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_150k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 145,001 to 150,000 (all rows, with and without mixup), its mean `cos_latent` is 0.82, against 0.996 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_150k.txt`).

At its 166k stop, its last stop, the run with no representation pair has a full-context GM-MASE of 0.8135 and a GM-CRPS of 0.5575. The differences to its 150k scores (0.8090 and 0.5588) are +0.0045 and −0.0013, both within the noise. Its GM-MASE is 0.0245 above its best stop (25k, 0.7890), more than the noise threshold (0.0186), so the test finds a divergence at 166k. Against the control at 166k, its GM-MASE is −0.0082, within the noise, and its GM-CRPS is −0.0108, better beyond the noise. With `--context 1024`, its GM-MASE is −0.0133 and its GM-CRPS is −0.0055 against the control at 166k, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep/stop_166k.md`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`). Over the steps 161,001 to 166,000 (all rows, with and without mixup), its mean `cos_latent` is 0.80, against 0.996 for the control (`results/timestral_w4096_tau25_cw20_matched_norep/cosines_166k.txt`).

S3 holds the 52 files that the S3 check covers, and the 2 final files that train.py writes at the end of the training (`results/timestral_w4096_tau25_cw20_matched_norep/final_files_check.txt`, `results/timestral_w4096_tau25_cw20_matched_norep/s3_complete_check.txt`).

## The run with no representation pair plus DropKey 0.25

The user (2026-12-10 12:48:53 UTC): "I think a negative result from the fork will teach us nothing, because it could just be the initial condition being wrong. so we need a fresh restart if we want to test this..." The user (2026-12-10 12:49:10 UTC): "And I'm not sure if 70% is resonable, thats a bit too agressive. even dropout is 10%." The user (2026-12-10 12:54:01 UTC): "We can try a fresh run, with dropkey (no covariate here) on top of the current one running. We can train for 50k steps. I think it should be enough to see if it's significatively different. And we will go with 25% drop I think. it's already quite high."

The run `timestral_w4096_tau25_cw20_matched_norep_dk025` uses the command of the run with no representation pair plus `--dropkey 0.25`, on the code `3ca9ebd8`, from step 0, to its 50k stop. The run then continued from its 50k save (the order of the user of 2026-12-11 10:29:44 UTC: "continue the dropkey, it looks good.") and ended right after its 110k save. Its control is the run with no representation pair. `--dropkey 0.25` masks each past key of the student encoder with the probability 0.25, and the teacher keeps the full context (`model.py`, `encode`). The only earlier DropKey run used 0.7, at tau 0.3 and the weight 1 (section "The pull of the 2 positive pairs on the 1 / 0.025 / 0.25 run").

The run started on 2026-12-10 at 13:07:50 UTC on cf-513k (an RTX 5090), at 2.05 steps/s in its first 10 minutes (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/speed_first10min_timestral_w4096_tau25_cw20_matched_norep_dk025.log`). Its data rows are the same as the rows of the control. From step 1 on, its cosines and its SIGReg values differ from the control, for 2 causes. The first cause is the DropKey mask: the mask changes the attention, and the code draws the mask on the GPU before the random SIGReg projections (`encode` of `model.py`, `sigreg` of `loss.py`, `latent_objective` of `train.py`). The second cause is the GPU: the control ran on an RTX 4090, and the CUDA random draws of the same seed differ between the RTX 4090 and the RTX 5090 (`results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/rng_check_cf-513i_cf-513j.log`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/first_rows_check.txt`).

At its 10k stop, the run has a full-context GM-MASE of 0.8201 and a GM-CRPS of 0.5677. Against the control at 10k, its GM-MASE is −0.0045 and its GM-CRPS is −0.0013, both within the noise. With `--context 1024`, its scores are 0.8521 GM-MASE and 0.5868 GM-CRPS. Against the control at 10k with `--context 1024`, its GM-MASE is +0.0013 and its GM-CRPS is +0.0001, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_10k.md`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`).

At its 25k stop, the run has a full-context GM-MASE of 0.8015 and a GM-CRPS of 0.5615. Against the control at 25k, its GM-MASE is +0.0125, within the noise. Its GM-CRPS is +0.0141, worse than the control beyond the noise (the noise threshold of GM-CRPS is 0.0105). With `--context 1024`, its scores are 0.8366 GM-MASE and 0.5827 GM-CRPS. Against the control at 25k with `--context 1024`, its GM-MASE is +0.0090 and its GM-CRPS is +0.0095, both within the noise (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_25k.md`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`).

At its 50k stop, the run has a full-context GM-MASE of 0.8032 and a GM-CRPS of 0.5527. Against the control at 50k (0.8055 and 0.5490), its GM-MASE is −0.0023 and its GM-CRPS is +0.0037, both within the noise. With `--context 1024`, its scores are 0.8391 GM-MASE and 0.5735 GM-CRPS. Against the control at 50k with `--context 1024` (0.8300 and 0.5670), its GM-MASE is +0.0091 and its GM-CRPS is +0.0065, both within the noise. Against its scores at 25k, its best stop, the differences are +0.0017 GM-MASE and −0.0088 GM-CRPS, both within the noise, so the test finds no divergence at 50k (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_50k.md`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`). The trainer stopped after its 50k save, at 22:09:41 UTC (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/logs/stop_at.log`). The 50k save pair is in S3 (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/s3_pair_check_50k.txt`).

The run resumed on 2026-12-11 at 11:00:18 UTC on cf-513n (an RTX 5090), from its 50k save pair with `--resume`. The resumed trainer writes the files `<run>_r2_*`. At step 50,001, the learning rate, `ema_tau` and the data rows equal the control. `ema_tau` and the data rows stay equal at 980 of 980 logged steps (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/resume_rows_check.txt`). The CUDA random generator starts again from the seed (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/resume_start_record.txt`).

At its 75k stop, the run has a full-context GM-MASE of 0.8149 and a GM-CRPS of 0.5635. Against the control at 75k (0.7991 and 0.5518), its GM-MASE is +0.0158, within the noise, and its GM-CRPS is +0.0117, worse beyond the noise. With `--context 1024`, its scores are 0.8569 GM-MASE and 0.5750 GM-CRPS. Against the control at 75k with `--context 1024` (0.8338 and 0.5804), its GM-MASE is +0.0231, worse beyond the noise, and its GM-CRPS is −0.0054, within the noise. Against its best stop (25k, 0.8015), its GM-MASE is +0.0134, within the noise, so the test finds no divergence at 75k (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_75k.md`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`). Over the steps 70,001 to 75,000 (all rows, with and without mixup), its mean `cos_latent` is 0.73, against 0.78 for the control (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/cosines_75k.txt`).

At its 100k stop, the run has a full-context GM-MASE of 0.8407 and a GM-CRPS of 0.5744. Against the control at 100k (0.8063 and 0.5553), its GM-MASE is +0.0344 and its GM-CRPS is +0.0191, both worse beyond the noise. With `--context 1024`, its scores are 0.8465 GM-MASE and 0.5818 GM-CRPS. Against the control at 100k with `--context 1024` (0.8426 and 0.5760), its GM-MASE is +0.0039 and its GM-CRPS is +0.0058, both within the noise. Its GM-MASE is 0.0392 above its best stop (25k, 0.8015), more than the noise threshold (0.0186), so the run diverges at 100k. The control diverges at 150k, 50k steps later (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_100k.md`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`). Over the steps 95,001 to 100,000 (all rows, with and without mixup), its mean `cos_latent` is 0.77, against 0.82 for the control (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/cosines_100k.txt`).

On the answer of an expert agent (PR comment 7635273258), the orchestrator agent stopped the run right after its 110k save: the trainer got SIGTERM at 21:21:11 UTC on 2026-12-11. The 110k save pair (the backbone and the optimizer states) is in S3, and the S3 check finds 19 of 19 files. The 110k save has no head and no score. The orchestrator agent destroyed cf-513n at 21:34:37 UTC (`results/timestral_w4096_tau25_cw20_matched_norep_dk025/logs_cf-513n/stop_at.log`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/s3_pair_check_110k.txt`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/s3_complete_check_110k.txt`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/destroy_cf-513n_65262623.log`).

## The run with no representation pair, DropKey 0.25 and the default negatives

The user (2026-12-11 15:19:37 UTC): "One more machine, retry the same we are training right now with dropkey bust without the matched negatives. But still without the trivial pair 9representation pair). One more machine. yeh thats life, it's expensive, I know."

The run `timestral_w4096_tau25_cw20_norep_dk025` uses the command of the DropKey 0.25 run without `--forecast-negatives matched`: the forecast f_t keeps the default negatives (the flag value `forecasts-rows`, section "Code"). It trains on the code `3ca9ebd8`, from step 0, with `--steps 166000`. Its control is the DropKey 0.25 run (`timestral_w4096_tau25_cw20_matched_norep_dk025`).

The run started on 2026-12-11 at 15:50:27 UTC on cf-513o (an RTX 5090), at 2.38 steps/s in its first 10 minutes (the control on cf-513n: 2.03). At step 1, its `ema_tau` and its `gap_latent` equal the control, and its loss differs (329.63 against 342.42). Its data rows and its `ema_tau` equal the control at 1,000 of 1,000 logged steps (`results/timestral_w4096_tau25_cw20_norep_dk025/start_record.txt`, `results/timestral_w4096_tau25_cw20_norep_dk025/first_rows_check.txt`). Its stops are 10k to 166k, as for the control.

At its 10k stop, the run has a full-context GM-MASE of 0.8300 and a GM-CRPS of 0.5682. Against the control at 10k, its GM-MASE is +0.0099 and its GM-CRPS is +0.0005, both within the noise. With `--context 1024`, its scores are 0.8564 GM-MASE and 0.5863 GM-CRPS. Against the control at 10k with `--context 1024`, its GM-MASE is +0.0043 and its GM-CRPS is −0.0005, both within the noise (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_10k.md`, `results/timestral_w4096_tau25_cw20_norep_dk025/scores.csv`). The control has scores up to 100k: it ended at its 110k save. Over the steps 5,001 to 10,000 (all rows, with and without mixup), the mean `cos_latent` of the run is 0.34, against 0.37 for the control (`results/timestral_w4096_tau25_cw20_norep_dk025/cosines_10k.txt`).

At its 25k stop, the run has a full-context GM-MASE of 0.8025 and a GM-CRPS of 0.5541. Against the control at 25k, its GM-MASE is +0.0010 and its GM-CRPS is −0.0074, both within the noise. With `--context 1024`, its scores are 0.8329 GM-MASE and 0.5719 GM-CRPS. Against the control at 25k with `--context 1024`, its GM-MASE is −0.0037, within the noise, and its GM-CRPS is −0.0108, better beyond the noise (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_25k.md`, `results/timestral_w4096_tau25_cw20_norep_dk025/scores.csv`). Over the steps 20,001 to 25,000 (all rows, with and without mixup), the mean `cos_latent` of the run is 0.58, against 0.61 for the control (`results/timestral_w4096_tau25_cw20_norep_dk025/cosines_25k.txt`).

At its 50k stop, the run has a full-context GM-MASE of 0.8671 and a GM-CRPS of 0.5965. Its GM-MASE is 0.0646 above its best stop (25k, 0.8025), more than the noise threshold (0.0186), so the run diverges at 50k. The control diverges at 100k, 50k steps later. Against the control at 50k (0.8032 and 0.5527), its GM-MASE is +0.0639 and its GM-CRPS is +0.0438, both worse beyond the noise. With `--context 1024`, its scores are 0.8380 GM-MASE and 0.5729 GM-CRPS. Against the control at 50k with `--context 1024`, its GM-MASE is −0.0011 and its GM-CRPS is −0.0006, both within the noise (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_50k.md`, `results/timestral_w4096_tau25_cw20_norep_dk025/scores.csv`). Over the steps 45,001 to 50,000 (all rows, with and without mixup), the mean `cos_latent` of the run is 0.62, against 0.63 for the control (`results/timestral_w4096_tau25_cw20_norep_dk025/cosines_50k.txt`).

On the answer of the expert agent (PR comment 7644457701), the run continues to its 75k stop. If its full-context GM-MASE at 75k is above 0.8211 (its best stop plus the noise threshold), the run stops after its next save.

At its 75k stop, the run has a full-context GM-MASE of 0.8261 and a GM-CRPS of 0.5693. Its GM-MASE is 0.0236 above its best stop (25k, 0.8025), more than the noise threshold (0.0186), so the run still diverges at 75k. Against the control at 75k (0.8149 and 0.5635), its GM-MASE is +0.0112 and its GM-CRPS is +0.0058, both within the noise. With `--context 1024`, its GM-MASE is better than the control at 75k beyond the noise (−0.0191), and its GM-CRPS is within the noise of the control (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_75k.md`, `results/timestral_w4096_tau25_cw20_norep_dk025/scores.csv`). For the 5 configurations of the first table of `stop_75k.md`, the MASE / seasonal naive MASE ratio falls at 75k but stays above its 25k value. For example, the ratio of m4_daily/D/short is 1.12 at 25k, 2.44 at 50k and 1.96 at 75k (`results/timestral_w4096_tau25_cw20_norep_dk025/stop_75k.md`). Over the steps 70,001 to 75,000 (all rows, with and without mixup), the mean `cos_latent` of the run is 0.71, against 0.73 for the control (`results/timestral_w4096_tau25_cw20_norep_dk025/cosines_75k.txt`).

By the rule of the expert answer (PR comment 7644457701), the 75k GM-MASE (0.8261) is above 0.8211, so the run stopped right after its 90k save: the trainer got SIGTERM at 09:30:22 UTC on 2026-12-12. The 90k save pair (the backbone and the optimizer states) is in S3, and the S3 check finds 29 of 29 files. The 90k save has no head and no score. The orchestrator agent destroyed cf-513o at 09:34 UTC (`results/timestral_w4096_tau25_cw20_norep_dk025/logs/stop_at.log`, `results/timestral_w4096_tau25_cw20_norep_dk025/s3_pair_check_90k.txt`, `results/timestral_w4096_tau25_cw20_norep_dk025/s3_complete_check_90k.txt`, `results/timestral_w4096_tau25_cw20_norep_dk025/elisa_logs/destroy_cf-513o_65302361.log`).

## L_align on synthetic rows only, window 8,192

The user (2026-12-11 11:12:58 UTC): "Could we train our setup L align on synthetic data only same exact mix as timestral? With the L align we just discussed that is good?" The user (11:13:36 UTC): "We could do maybe a 320k train? Single cheap machine?" The user (11:13:52 UTC): "same window size as "Current Timestral run (#25)"." The approval of the user (15:22:20 UTC): "I will add credit, but I don't think you need any word from me. Show me the table imediately."

The run `timestral_w8192_align_rep1c_synth` uses L_align with `--rep-weight 1 --rep-positive constant --ema-schedule constant`, on a window of 8,192 values, with the seed 0 and 320,000 steps (`results/timestral_w8192_align_rep1c_synth/run.env`). Each batch holds 0 real, 4 forked ARMA, 126 composite and 126 crossfade rows: the mix of the Timestral run synthetic8h_const. The code `5642826f` adds this synthetic-only mix (PR comments 7619070093 and 7619476266). At the seed 0, the first 2 batches of 256 x 8,192 values equal the rows of the Timestral code bit for bit (`tests/test_synthetic_only.py`). The design follows the answer of an expert agent (PR comment 7618861589): no `--covariates`, a constant teacher momentum, and the stops 10k, 25k, 50k, 75k, 160k, 240k and 320k. At each stop, the trainer stops at its save, the head and the 2 B4 scores (the full window and `--context 1024`) run alone, then the trainer resumes from that save.

A 300-step test ran on cf-513p (an RTX 6000 Ada) and on cf-513q (an RTX 5090). The trainer makes 0.74 to 0.75 steps/s on the 6000 Ada and 1.01 to 1.02 steps/s on the 5090, with a peak memory of 28,238 and 28,346 MiB (`results/timestral_w8192_align_rep1c_synth/start_record.txt`). On the 5090, a head needs 16,586 MiB, so no head fits beside the trainer. The cost model of 320,000 steps with the 7 stops prefers the 5090, so the run moved to cf-513q (the rule of the orchestrator agent: move only when the cost is lower by more than about 10 %). The corrected estimate (2026-12-11 20:14 UTC): 111 h and 76 USD for the 5090 with the trainer stopped for each head and its 2 scores, against 135 h and 90 USD for the 6000 Ada with the heads beside the trainer: a cost 16 % lower on the 5090 (`results/timestral_w8192_align_rep1c_synth/cost_model.txt`). The orchestrator agent destroyed cf-513p at 17:05:05 UTC (`results/timestral_w8192_align_rep1c_synth/elisa_logs/destroy_cf-513p_65306648.log`).

The run started on cf-513q on 2026-12-11 at 17:00:01 UTC, from step 0 (`results/timestral_w8192_align_rep1c_synth/start_record.txt`). The comparison of each stop uses the Timestral scores of the same mix (`results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv`). At its 10k stop, at the full context of 8,192 values, the run has a GM-MASE of 0.8668 and a GM-CRPS of 0.6011 (`results/timestral_w8192_align_rep1c_synth/stop_10k.md`, `results/timestral_w8192_align_rep1c_synth/scores.csv`).

By term, the 10k GM-MASE of the run is 0.8413 (short), 0.8905 (medium) and 0.9124 (long). With `--context 1024`, its scores are 0.8960 GM-MASE and 0.6223 GM-CRPS. At 10k and at the full context of 8,192 values, our run is lower than the Timestral run synthetic8h_const by 0.0965 GM-MASE and 0.0605 GM-CRPS. This difference is the joint effect of 3 changes (the expert answer, PR comment 7618861589): our head trains on real GiftEvalPretrain rows, our model has a different size, and our patch has 16 values against 32. At the first pause, the trainer stopped after its 10k save (2026-12-11 19:44:31 UTC), the head trained alone from 19:45 to 22:38 UTC, and the 2 scores ran to 22:52 UTC (`results/timestral_w8192_align_rep1c_synth/logs/stop_at.log`, `results/timestral_w8192_align_rep1c_synth/logs/pause_loop.log`, `results/timestral_w8192_align_rep1c_synth/logs/head_10k.log`). The trainer resumed from its 10k save at 22:52:49 UTC: it writes the files `_r2_*`, and its synthetic rows continue from the value `synth_rows_consumed` of the save (`results/timestral_w8192_align_rep1c_synth/logs/supervise.log`, `results/timestral_w8192_align_rep1c_synth/start_record.txt`).

At its 25k stop, at the full context of 8,192 values, the run has a GM-MASE of 0.8608 and a GM-CRPS of 0.5852 (at 10k: 0.8668 and 0.6011). By term, its 25k GM-MASE is 0.8357 (short), 0.8873 (medium) and 0.9023 (long). With `--context 1024`, its scores are 0.9290 GM-MASE and 0.6354 GM-CRPS (at 10k: 0.8960 and 0.6223). The Timestral run synthetic8h_const has no 25k score (`results/timestral_w8192_align_rep1c_synth/stop_25k.md`, `results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv`). At the second pause, the trainer stopped after its 25k save (2026-12-12 02:59:50 UTC), the head trained alone for 2.6 h, and the 2 scores ran for 13 minutes (`results/timestral_w8192_align_rep1c_synth/logs/pause_loop.log`, `results/timestral_w8192_align_rep1c_synth/logs/stop_at.log`). The trainer resumed from its 25k save at 05:47:59 UTC: it writes the files `_r3_*` (`results/timestral_w8192_align_rep1c_synth/logs/supervise.log`).

At its 50k stop, at the full context of 8,192 values, the run has a GM-MASE of 0.8658 and a GM-CRPS of 0.5900 (at 25k: 0.8608 and 0.5852). By term, its 50k GM-MASE is 0.8420 (short), 0.8877 (medium) and 0.9081 (long). With `--context 1024`, its scores are 0.9281 GM-MASE and 0.6323 GM-CRPS (at 25k: 0.9290 and 0.6354). Its 50k GM-MASE is 0.0050 above its best stop (25k, 0.8608), within the noise threshold (0.0186), so the run does not diverge at 50k. At 50k and at the full context, our run is lower than the Timestral run synthetic8h_const by 0.0609 GM-MASE and 0.0487 GM-CRPS (`results/timestral_w8192_align_rep1c_synth/stop_50k.md`, `results/timestral_w8192_align_rep1c_synth/scores.csv`, `results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv`).

At the third pause, the trainer stopped after its 50k save (2026-12-12 12:39:45 UTC), the head trained alone for 3.0 h, and the 2 scores ran for 14 minutes (`results/timestral_w8192_align_rep1c_synth/logs/stop_at.log`, `results/timestral_w8192_align_rep1c_synth/logs/pause_loop.log`). The trainer resumed from its 50k save at 15:56:19 UTC: it writes the files `_r4_*` (`results/timestral_w8192_align_rep1c_synth/logs/supervise.log`).

| Stop | This run | synthetic8h_const |
|---|---|---|
| 10k | 0.8668 / 0.6011 | 0.9633 / 0.6616 |
| 20k | - | 0.9487 / 0.6579 |
| 25k | 0.8608 / 0.5852 | - |
| 30k | - | 0.9160 / 0.6379 |
| 40k | - | 0.9293 / 0.6438 |
| 50k | 0.8658 / 0.5900 | 0.9267 / 0.6387 |

*GM-MASE / GM-CRPS at the full context of each run (8,192 values, `results/timestral_w8192_align_rep1c_synth/scores.csv`, `results/timestral_w8192_align_rep1c_synth/timestral_synthetic8h_const_scores.csv`).*

## The parts of the training loss

![](plots/loss_parts.png)
*Weighted parts of the training loss for the window 1,024 runs (top, to 100k) and the window 4,096 runs (bottom, to 80k), with a line at the code switch.*

Each panel stacks the weighted parts, averaged in bins on a logarithmic step scale.

The window 4,096 parts have the same shape as the window 1,024 parts of the same loss. The L_align level is the same. The contrastive loss part is about 8 % higher (49.9 against 46.1 near the last stop, `results/loss_parts_binned.csv`). Each part keeps the same level through the code switch.

## The data check

![](plots/data_check.png)
*The first batch of the loader, by row type.*

The batch contains 204 real, 26 composite and 26 crossfade rows of 1,024 values, with mixup probability 0.3 (`results/data_check.txt`). A composite row is synthetic (ARMA series and waves, TimesFM style), and a crossfade row blends 2 rows from the same batch. A mixup panel shows the blend (dark) and its 2 parents (gray).

## L_align with covariates, L_rep weight 1 and a constant positive

The user (2026-12-10 12:46:58 UTC): "It's an extra flag, to handle covariate. But we will use it in the final training setup." The user (12:55:37 UTC): "For the covariate, the question is essentially for L align right. We will take our L_align best run from here, add add the covariate, and compare to the previous L_align we did. We can't change anything else than covariate, otherwise we won't have a baseline to compare." The user (13:03:38 UTC): "So we change the L_rep at coef 1 with no trivial positiv (use cosntant 1 instead) AND the covariate flag." The user (13:04:55 UTC): "Your sugestion is wrong. THere is no point in testing covariate if the loss don't use the data."

The run `timestral_w4096_align_cov_rep1c` uses the command of `timestral_w4096_align` (L_align, horizons 1 to 32, window 4,096) plus `--covariates --rep-weight 1 --rep-positive constant`, to its 80k save. Its baseline is `timestral_w4096_align`.

With `--covariates`, each GiftEvalPretrain draw is one series: its target rows and its past covariate rows (`past_feat_dynamic_real`), cut at the same start. The variate attention reads the rows of a series through the mask `variate_firewall` of the released Timestral code: a past covariate row reads no target row. The rows of a series share their forecast blocks. A past covariate row has no forecast term. It stays in L_rep and in SIGReg. Before this flag, each covariate was an extra univariate row. On the full index, 24.4 % of the GiftEvalPretrain rows are past covariates (`README.md`, section "The covariates"). The first batch of the run has 163 target rows and 41 past covariate rows of the 204 GiftEvalPretrain rows (`results/timestral_w4096_align_cov_rep1c/first_batch.txt`).

With `--rep-positive constant`, the positive cosine of L_rep is the constant 1, with no gradient. Thus L_rep pushes the negatives only. `--rep-weight 1` sets the weight of L_rep to 1 (the default of L_align is 0.1).

The expert audits (PR comments 7587698051 and 7591757056) give 2 rules of the code:

- At the query slots, a token is active only when it reads a real key of its own row before its block. An inactive token gets no loss and no reader. This rule is ours: the released code keeps each row as a key at the query slots.
- A row that starts late has no forecast term in the blocks that start at or before its own first real patch.

The first start, on the code `b587ca3f`, failed. The Adam state `exp_avg_sq` of `forecast_query` (zeros at init) was inf from the first save (step 250), so the forecast query did not learn. The losses stayed finite. The run stopped at step 10,000 and is kept as `timestral_w4096_align_cov_rep1c_fqinf` (`results/timestral_w4096_align_cov_rep1c_fqinf/optimizer_state_check.txt`). The cause: some past covariate rows start after their target, and their query tokens read no real key. These tokens stayed 0, the targets read them in the variate attention, and each RMSNorm of 0 grew the gradient. The fix `8b6a790b` is the first rule above. In 300 steps of `grad_check.py` with late rows, the largest gradient of `forecast_query` is 2.0e15 before the fix and 5.7e2 after it (`results/covariates/grad_check_300.txt`).

The run started again on 2026-12-10 at 15:38:13 UTC, from step 0, on cf-513m (an RTX 5090), on the code `8b6a790b`, at 2.53 steps/s (`results/timestral_w4096_align_cov_rep1c/elisa_logs/speed_first10min_timestral_w4096_align_cov_rep1c.log`). All 117 optimizer states are finite at the 0k and 1k saves (`results/timestral_w4096_align_cov_rep1c/optimizer_check_0k_1k.txt`). `forecast_query` moves: its L2 norm is 0.0107 at step 250 and 0.0453 at 1k (`results/timestral_w4096_align_cov_rep1c/score_parity_check.txt`).

`score.py` of the code `8b6a790b` gives the stored 25k scores of the baseline again: 0.8010 GM-MASE and 0.5578 GM-CRPS, the same values for all 97 configurations (`results/timestral_w4096_align_cov_rep1c/score_parity_check.txt`). Thus the univariate scores of the run and of the baseline are comparable.

| Stop | GM-MASE / GM-CRPS, run | baseline | with `--context 1024`, run | baseline | multivariate protocol, run |
|---|---|---|---|---|---|
| 10k | 0.8255 / 0.5643 | 0.8287 / 0.5696 | 0.8557 / 0.5866 | 0.8588 / 0.5929 | 0.8820 / 0.5648 |
| 25k | 0.8180 / 0.5587 | 0.8010 / 0.5578 | 0.8463 / 0.5882 | 0.8328 / 0.5768 | 0.8280 / 0.5607 |
| 50k | 0.8111 / 0.5508 | 0.8143 / 0.5586 | 0.8404 / 0.5977 | 0.8368 / 0.5856 | 0.8146 / 0.5524 |
| 75k | 0.7954 / 0.5484 | 0.8158 / 0.5529 | 0.8277 / 0.5783 | 0.8366 / 0.5743 | 0.8078 / 0.5520 |

*GM-MASE / GM-CRPS of the run (`results/timestral_w4096_align_cov_rep1c/scores.csv`, multivariate protocol: its row `b4_mv`) and of the baseline `timestral_w4096_align` (`results/scores.csv`), at the full context and with `--context 1024`. The baseline has no multivariate score. Noise thresholds: 0.0186 GM-MASE and 0.0105 GM-CRPS (`results/score_table.txt`).*

At the 10k stop at the full context, the differences to the baseline are −0.0032 GM-MASE and −0.0053 GM-CRPS. With `--context 1024`, the differences are −0.0031 GM-MASE and −0.0063 GM-CRPS. All 4 differences are within the noise thresholds (`results/timestral_w4096_align_cov_rep1c/stop_10k.md`).

The multivariate protocol (`score.py --mode multivariate --copy-from`) scores the target variates of a series together with their past covariates. 47 of the 97 configurations have a multivariate value of their own, and the other 50 copy their univariate row (`results/timestral_w4096_align_cov_rep1c/eval/10k/b4_8b6a790b/all_results.csv`, `results/timestral_w4096_align_cov_rep1c/eval/10k/b4_mv_8b6a790b/all_results.csv`, `results/timestral_w4096_align_cov_rep1c/mv_vs_univariate_10k.txt`). At 10k, the multivariate protocol gives 0.8820 GM-MASE and 0.5648 GM-CRPS. Against the univariate protocol of the same run (0.8255 and 0.5643), the differences are +0.0565 GM-MASE and +0.0005 GM-CRPS. One configuration gives most of the GM-MASE difference: `bitbrains_fast_storage/5T/long`, with a MASE of 54.27, against 0.9545 in the univariate protocol. Without this configuration, the GM-MASE is 0.8461 in the multivariate protocol and 0.8254 in the univariate protocol.

The cause (`results/timestral_w4096_align_cov_rep1c/mv_outlier_10k/mv_outlier_10k.txt`):

- The 3 bitbrains configurations with the largest ratio of multivariate MASE to univariate MASE have 4,500 windows. In 5 of these windows, the target is zeros with a few nonzero values. The model reads the zeros before the first nonzero value as left padding. Thus the target starts at patch 212 to 246 of 256, and its seasonal error is 0.0002 to 0.02.
- In each of these 5 windows, the largest value of the multivariate median forecast is between 148 and 3,511. The univariate median forecast is at most 0.0604. Covariate 0 (values from 10^4 to 10^6) gives the large forecast through the variate attention. MASE divides the error by the seasonal error: one window gives 98 % of the MASE sum of its configuration.
- The scorer computes what the model computes in training: the query tokens of the first rollout pass are those of the training pass (largest difference 2.3e-6). On the other windows of the 3 configurations, the mean multivariate MASE is lower than the mean univariate MASE. The multivariate GM-CRPS of the 3 configurations is 0.5440, against 0.5942 in the univariate protocol.

At its 25k stop, the run has a full-context GM-MASE of 0.8180 and a GM-CRPS of 0.5587. Against the baseline at 25k, its GM-MASE is +0.0170 and its GM-CRPS is +0.0009, both within the noise. With `--context 1024`, its scores are 0.8463 GM-MASE and 0.5882 GM-CRPS. Against the baseline at 25k with `--context 1024`, its GM-MASE is +0.0135, within the noise. Its GM-CRPS is +0.0114, worse than the baseline beyond the noise (the noise threshold of GM-CRPS is 0.0105). In the multivariate protocol at 25k, its scores are 0.8280 GM-MASE and 0.5607 GM-CRPS. Against the univariate protocol of the same stop (0.8180 and 0.5587), the differences are +0.0100 GM-MASE and +0.0020 GM-CRPS. `bitbrains_fast_storage/5T/long` has a MASE of 2.58 in the multivariate protocol, against 0.94 in the univariate protocol. Without this configuration, the GM-MASE is 0.8194 in the multivariate protocol and 0.8179 in the univariate protocol (`results/timestral_w4096_align_cov_rep1c/stop_25k.md`, `results/timestral_w4096_align_cov_rep1c/scores.csv`, `results/timestral_w4096_align_cov_rep1c/mv_vs_univariate_25k.txt`).

At the 50k stop with the full context, the run has differences of −0.0032 GM-MASE and −0.0078 GM-CRPS to the baseline, both within the noise. With `--context 1024`, the GM-MASE difference to the baseline is +0.0036, within the noise. With `--context 1024`, the GM-CRPS difference to the baseline is +0.0121, worse than the baseline beyond the noise. At 50k, the multivariate protocol has differences of +0.0035 GM-MASE and +0.0016 GM-CRPS to the univariate protocol. `bitbrains_fast_storage/5T/long` has a MASE of 0.9236 in the multivariate protocol, against 0.9254 in the univariate protocol (`results/timestral_w4096_align_cov_rep1c/stop_50k.md`, `results/timestral_w4096_align_cov_rep1c/scores.csv`, `results/timestral_w4096_align_cov_rep1c/mv_vs_univariate_50k.txt`).

At the 75k stop with the full context, the run has differences of −0.0204 GM-MASE and −0.0045 GM-CRPS to the baseline. Its GM-MASE is better than the baseline beyond the noise. Its GM-CRPS is within the noise. With `--context 1024`, the differences to the baseline are −0.0089 GM-MASE and +0.0040 GM-CRPS, both within the noise (`results/timestral_w4096_align_cov_rep1c/stop_75k.md`, `results/timestral_w4096_align_cov_rep1c/scores.csv`).

At 75k, the multivariate protocol has differences of +0.0124 GM-MASE and +0.0036 GM-CRPS to the univariate protocol. `bitbrains_fast_storage/H/short` has a MASE of 2.19 in the multivariate protocol, against 0.99 in the univariate protocol. Without this configuration, the GM-MASE is 0.8016 in the multivariate protocol and 0.7957 in the univariate protocol (`results/timestral_w4096_align_cov_rep1c/mv_vs_univariate_75k.txt`). Of the 47 configurations with a multivariate value of their own, 25 have a higher MASE in the multivariate protocol, and 22 have a lower MASE (`results/timestral_w4096_align_cov_rep1c/scores.csv`, `results/timestral_w4096_align_cov_rep1c/mv_vs_univariate_75k.txt`).

## The window 1,024 runs at their 100k stop

The L_align score changes stay inside the noise thresholds from 50k to 100k. For contrastive loss tau 0.3, both scores worsen at each stop after 10k and exceed dark green (our L_align reference) from 50k onward.

## The stopped runs

The L_align run with blocks of 1 to 4 patches ended at its planned 100k save (`results/timeline.txt`). The user stopped the contrastive loss run with these blocks at step 22,848 (the last row of `results/run2/timestral_query_tau03_losses.csv.gz`) because the blocks were too short: "we should have potentially full context C (is it 1024 or 4096 ?) divided by 16: so C/16 blocks, so there should be this number minus 1 quries token", and "If you ar enot doing this then likely we have to stop and redo the runs."

## The switch to the fast code

The user: "I think you want to immediately merge the code, then work to write a version of the code identique same numbers but around 10x faster (or at least 2x faster) and benchmark and prov it's faster, then switch the box to this new version of the code." The fast code `0ea3a758` has the same math, with Triton kernels for the series negatives and the SIGReg sums, and compiled layers. The contrastive loss run changed to the fast code at its 25k save, and the L_align run at its 30k save. Each check ran on the run's RTX 5090, at 256 rows of 4,096 values (`results/speed/switch/switch_summary.tsv`). A head training ran on the same GPU during the speed measurements.

| Check at the switch save | Contrastive loss tau 0.3, at 25k | L_align, at 30k |
|---|---|---|
| Relative L2 gradient difference, fast code against old code (‖fast − old‖ / ‖old‖) | 7.5e-4 | 7.5e-3 |
| Relative L2 gradient difference, old code bf16 against fp32 (the bf16 rounding) | 1.4e-3 | 7.3e-3 |
| Speed of the old code (steps/s, 2 measurements) | 0.43, 0.37 | 0.54, 0.53 |
| Speed of the fast code (steps/s, 2 measurements) | 1.60, 1.42 | 2.09, 1.88 |
| Peak memory of one old-code step (MiB) | 20,140 | 20,136 |
| Peak memory of one fast-code step (MiB) | 14,390 | 13,860 |
| First steps after the switch | 600 steps, 0 NaN or infinite values | 718 steps, 0 NaN or infinite values |
| Mean loss shift after the switch (in old-code standard deviations) | −0.03 | −0.26 |

The gradient difference between the 2 codes has the size of the bf16 rounding of the old code. The 50k and 75k evaluations give the first scores after the code switch. The table above, the head comparison (the same training rows for 150 steps, largest relative loss difference 1.4e-05, `results/speed/head_pair.txt`), and unchanged `score.py` support score comparisons across the code switch.

## The score table

Each difference is the run's score minus the mean of dark green (2 seeds) at the same stop. The verdict rule uses training-noise thresholds of 0.0186 for GM-MASE and 0.0105 for GM-CRPS (`results/score_table.txt`). Context 1,024 for a window 4,096 run: the same save, scored with the last 1,024 values (`--context 1024`). The 2 Timestral-5M rows are in value space: the model forecasts the values, not the latents.

| Model and loss | Stop (training steps) | Context | GM-MASE | GM-CRPS | GM-MASE difference | GM-CRPS difference |
|---|---|---|---|---|---|---|
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 25k | 4,096 | 0.801 | 0.558 | −0.169 | −0.120 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 25k | 1,024 | 0.833 | 0.577 | −0.137 | −0.101 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 75k | 4,096 | 0.816 | 0.553 | −0.131 | −0.109 |
| Timestral backbone, L_align, horizons 1 to 32, window 4,096 | 75k | 1,024 | 0.837 | 0.574 | −0.110 | −0.088 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 32, window 4,096 | 25k | 4,096 | 0.830 | 0.579 | −0.141 | −0.099 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 32, window 4,096 | 25k | 1,024 | 0.857 | 0.595 | −0.113 | −0.083 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 32, window 4,096 | 75k | 4,096 | 0.875 | 0.598 | −0.072 | −0.064 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 32, window 4,096 | 75k | 1,024 | 0.884 | 0.610 | −0.063 | −0.052 |
| Timestral backbone, L_align, horizons 1 to 8 | 50k | 1,024 | 0.844 | 0.591 | −0.106 | −0.072 |
| Timestral backbone, L_align, horizons 1 to 8 | 75k | 1,024 | 0.844 | 0.589 | −0.102 | −0.073 |
| Timestral backbone, L_align, horizons 1 to 8 | 100k | 1,024 | 0.853 | 0.596 | −0.090 | −0.066 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 8 | 10k | 1,024 | 0.895 | 0.621 | −0.125 | −0.083 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 8 | 100k | 1,024 | 1.085 | 0.774 | +0.142 | +0.113 |
| Timestral backbone, L_align, horizons 1 to 4 (stopped after its 100k save) | 100k | 1,024 | 0.848 | 0.594 | −0.095 | −0.068 |
| Timestral backbone, contrastive loss tau 0.3, horizons 1 to 4 (stopped at step 22,848) | 10k | 1,024 | 0.889 | 0.627 | −0.130 | −0.078 |
| Our backbone, L_align (dark green, mean of 2 seeds) | 10k, 100k | 1,024 | 1.019, 0.943 | 0.704, 0.661 | | |
| Our backbone, contrastive loss tau 0.3 | 10k, 100k | 1,024 | 0.993, 0.952 | 0.699, 0.677 | | |
| Our best Timestral-5M training (value space, at 166k) | — | — | 0.800 | 0.541 | | |
| Released Timestral-5M (value space) | — | 8,192 | 0.715 | 0.486 | | |

## The checks

| Check | Evidence file | Result |
|---|---|---|
| Parity with the Timestral code | `results/parity.txt`, and `results/window4096/parity_fused.txt` for the fused attention kernel | largest difference 4.77e-07, PASS |
| The data mix against the recipe | `results/mix_check.txt` | the default `--mix timestral` is the composite recipe, PASS |
| The test suite (code `b08318fa`) | `results/tests_b08318fa.txt` | 83 passed in 45 s, no skip |
| The test suite (code `76227923`) | `results/tests_76227923.txt` | 103 passed, no skip |
| The test suite (fast code `0ea3a758`) | `results/speed/switch/tests_0ea3a758.txt` | 118 passed in 71 s, no skip |
| The stop of each window 4,096 run | `results/stops_check_w4096.txt` | each trainer stopped right after its 80k save, with a head and 2 B4 scores for each stop from 10k to 75k: ALL CHECKS PASS |
| The 80k save of each window 4,096 run in S3 | `results/run5/s3_pair_check_80k.txt`, `results/run6/s3_pair_check_80k.txt` | md5 = ETag, the backbone and optimizer files load at step 80,000, all values finite, PASS |
| All S3 files of each window 4,096 run | `results/run5/s3_complete_check.txt`, `results/run6/s3_complete_check.txt` | COMPLETE, 24 of 24 files for each run |
| First 2,000 training steps of each run | `first_2000_steps.txt` in `results/run3/` to `results/run6/` | 0 NaN or infinite values, weighted components sum to the total loss |
| The GPU check before each window 4,096 run | `results/run5/gpu_check/gpu_check.txt`, `results/run6/gpu_check/gpu_check.txt` | one backbone training step while head training runs, each with 256 rows of 4,096 values: sums of peak memory use of 28,354 and 28,358 MiB out of 32,607 MiB, PASS |
| The first save (5k) of each window 4,096 run | `results/run5/first_save_check/first_save_check.txt`, `results/run6/first_save_check/first_save_check.txt` | the backbone and optimizer files load, and the raw B4 values are finite at both contexts (0 NaN or infinite values in 854,077,959 values), PASS |

## Scores and loss parts of the window 4,096 runs

| Stop | L_align, horizons 1 to 32, window 4,096 | with `--context 1024` | L_align, horizons 1 to 8 | Contrastive loss tau 0.3, horizons 1 to 32, window 4,096 | with `--context 1024` | Contrastive loss tau 0.3, horizons 1 to 8 |
|---|---|---|---|---|---|---|
| 10k | 0.8287 / 0.5696 | 0.8588 / 0.5929 | 0.8682 / 0.6099 | 0.8614 / 0.5918 | 0.8773 / 0.6048 | 0.8945 / 0.6214 |
| 25k | 0.8010 / 0.5578 | 0.8328 / 0.5768 | 0.8600 / 0.6035 | 0.8295 / 0.5785 | 0.8568 / 0.5953 | 0.9430 / 0.6598 |
| 50k | 0.8143 / 0.5586 | 0.8368 / 0.5856 | 0.8441 / 0.5915 | 0.8510 / 0.5958 | 0.8689 / 0.6055 | 1.0004 / 0.7053 |
| 75k | 0.8158 / 0.5529 | 0.8366 / 0.5743 | 0.8445 / 0.5893 | 0.8748 / 0.5981 | 0.8837 / 0.6096 | 1.0339 / 0.7208 |

*GM-MASE / GM-CRPS at each stop (B4, `results/scores.csv`), with the window 1,024 runs at the same stops.*

| Run | Stop | GM-MASE | GM-MASE 4 / 1 / 1 | Difference | GM-CRPS | GM-CRPS 4 / 1 / 1 | Difference |
|---|---|---|---|---|---|---|---|
| 4 / 0.1 / 1 | 10k | 0.8837 | 0.8773 | +0.0064 | 0.6038 | 0.6048 | −0.0010 |
| 4 / 0.1 / 1 | 25k | 0.8519 | 0.8568 | −0.0049 | 0.5884 | 0.5953 | −0.0069 |
| 1 / 0.025 / 0.25 | 10k | 0.8698 | 0.8773 | −0.0075 | 0.5975 | 0.6048 | −0.0073 |
| 1 / 0.025 / 0.25 | 25k | 0.8488 | 0.8568 | −0.0080 | 0.5826 | 0.5953 | −0.0127 |
| 1 / 0.025 / 0.25 | 50k | 0.8554 | 0.8689 | −0.0135 | 0.6162 | 0.6055 | +0.0107 |
| 1 / 0.025 / 0.25, tau 2.5 | 10k | 0.8588 | 0.8773 | −0.0185 | 0.6068 | 0.6048 | +0.0020 |
| 1 / 0.025 / 0.25, tau 2.5 | 25k | 0.8399 | 0.8568 | −0.0169 | 0.5822 | 0.5953 | −0.0131 |
| 1 / 0.025 / 0.25, tau 2.5 | 50k | 0.8573 | 0.8689 | −0.0116 | 0.5857 | 0.6055 | −0.0198 |
| 1 / 0.025 / 0.25, tau 2.5 | 75k | 0.8667 | 0.8837 | −0.0170 | 0.5966 | 0.6096 | −0.0130 |
| 1 / 0.025 / 0.25, DropKey 0.7 | 10k | 0.8750 | 0.8773 | −0.0023 | 0.6023 | 0.6048 | −0.0025 |
| 1 / 0.025 / 0.25, DropKey 0.7 | 25k | 0.8605 | 0.8568 | +0.0037 | 0.6012 | 0.5953 | +0.0059 |
| 1 / 0.025 / 0.25, DropKey 0.7 | 50k | 0.8603 | 0.8689 | −0.0086 | 0.6067 | 0.6055 | +0.0012 |
| 20 / 0.025 / 0.25, tau 2.5 | 10k | 0.8616 | 0.8773 | −0.0157 | 0.5891 | 0.6048 | −0.0157 |
| 20 / 0.025 / 0.25, tau 2.5 | 25k | 0.8333 | 0.8568 | −0.0235 | 0.5680 | 0.5953 | −0.0273 |
| 20 / 0.025 / 0.25, tau 2.5 | 50k | 0.8375 | 0.8689 | −0.0314 | 0.5779 | 0.6055 | −0.0276 |
| 20 / 0.025 / 0.25, tau 2.5 | 75k | 0.8343 | 0.8837 | −0.0494 | 0.5825 | 0.6096 | −0.0271 |
| 20 / 0.025 / 0.25, tau 2.5, constant teacher momentum | 10k | 0.8617 | 0.8773 | −0.0156 | 0.5886 | 0.6048 | −0.0162 |
| 20 / 0.025 / 0.25, tau 2.5, constant teacher momentum | 25k | 0.8345 | 0.8568 | −0.0223 | 0.5737 | 0.5953 | −0.0216 |
| 20 / 0.025 / 0.25, tau 2.5, constant teacher momentum | 50k | 0.8423 | 0.8689 | −0.0266 | 0.5797 | 0.6055 | −0.0258 |
| 20 / 0.025 / 0.25, tau 2.5, no teacher | 10k | 1.4354 | 0.8773 | +0.5581 | 0.9985 | 0.6048 | +0.3937 |
| 20 / 0.025 / 0.25, tau 2.5, no teacher | 25k | 1.4830 | 0.8568 | +0.6262 | 1.0111 | 0.5953 | +0.4158 |
| 100 / 0.025 / 0.25, tau 2.5 | 10k | 0.8750 | 0.8773 | −0.0023 | 0.6012 | 0.6048 | −0.0036 |
| 100 / 0.025 / 0.25, tau 2.5 | 25k | 0.8416 | 0.8568 | −0.0152 | 0.5769 | 0.5953 | −0.0184 |
| 100 / 0.025 / 0.25, tau 2.5 | 50k | 0.8466 | 0.8689 | −0.0223 | 0.5809 | 0.6055 | −0.0246 |
| 100 / 0.025 / 0.25, tau 2.5 | 75k | 0.8501 | 0.8837 | −0.0336 | 0.5836 | 0.6096 | −0.0260 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 10k | 0.8611 | 0.8773 | −0.0162 | 0.5905 | 0.6048 | −0.0143 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 25k | 0.8326 | 0.8568 | −0.0242 | 0.5719 | 0.5953 | −0.0234 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 50k | 0.8480 | 0.8689 | −0.0209 | 0.5849 | 0.6055 | −0.0206 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 75k | 0.8471 | 0.8837 | −0.0366 | 0.5803 | 0.6096 | −0.0293 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 10k | 0.8508 | 0.8773 | −0.0265 | 0.5867 | 0.6048 | −0.0181 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 25k | 0.8276 | 0.8568 | −0.0292 | 0.5732 | 0.5953 | −0.0221 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 50k | 0.8300 | 0.8689 | −0.0389 | 0.5670 | 0.6055 | −0.0385 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 75k | 0.8338 | 0.8837 | −0.0499 | 0.5804 | 0.6096 | −0.0292 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 10k | 0.8521 | 0.8773 | −0.0252 | 0.5868 | 0.6048 | −0.0180 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 25k | 0.8366 | 0.8568 | −0.0202 | 0.5827 | 0.5953 | −0.0126 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 50k | 0.8391 | 0.8689 | −0.0298 | 0.5735 | 0.6055 | −0.0320 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 75k | 0.8569 | 0.8837 | −0.0268 | 0.5750 | 0.6096 | −0.0346 |
| 20 / 0.025 / 0.25, tau 2.5, no representation pair, DropKey 0.25 | 10k | 0.8564 | 0.8773 | −0.0209 | 0.5863 | 0.6048 | −0.0185 |
| 20 / 0.025 / 0.25, tau 2.5, no representation pair, DropKey 0.25 | 25k | 0.8329 | 0.8568 | −0.0239 | 0.5719 | 0.5953 | −0.0234 |
| 20 / 0.025 / 0.25, tau 2.5, no representation pair, DropKey 0.25 | 50k | 0.8380 | 0.8689 | −0.0309 | 0.5729 | 0.6055 | −0.0326 |
| 20 / 0.025 / 0.25, tau 2.5, no representation pair, DropKey 0.25 | 75k | 0.8378 | 0.8837 | −0.0459 | 0.5755 | 0.6096 | −0.0341 |

*Scores and differences (the run minus the reference 4 / 1 / 1) with `--context 1024`, at the same stop (`results/timestral_w4096_tau03_sigrege01/scores.csv`, `results/timestral_w4096_tau03_cw1/scores.csv`, `results/timestral_w4096_tau25_cw1/scores.csv`, `results/timestral_w4096_tau03_cw1_dk07/scores.csv`, `results/timestral_w4096_tau25_cw20/scores.csv`, `results/timestral_w4096_tau25_cw20_ema_const/scores.csv`, `results/timestral_w4096_tau25_cw20_ema0/scores.csv`, `results/timestral_w4096_tau25_cw100/scores.csv`, `results/timestral_w4096_tau25_cw20_matched/scores.csv`, `results/timestral_w4096_tau25_cw20_matched_norep/scores.csv`, `results/timestral_w4096_tau25_cw20_matched_norep_dk025/scores.csv`, `results/timestral_w4096_tau25_cw20_norep_dk025/scores.csv`, `results/scores.csv`).*

| Run | 4 × contrastive loss | Weighted SIGReg on e | Weighted SIGReg on h |
|---|---|---|---|
| 4 / 0.1 / 1 | 49.850 | 0.373 | 0.158 |
| 4 / 1 / 1 (reference) | 49.952 | 3.296 | 0.171 |

*Weighted means over steps 20,001 to 25,000 (`results/timestral_w4096_tau03_sigrege01/loss_parts.txt`).*

## Setup

```bash
# code 1080cb66, one run on one RTX 5090 server, stop by hand after the 100k save
python3 train.py --arch timestral --query-tokens --steps 166000 --run-name timestral_dhf8_align
python3 train.py --arch timestral --query-tokens --steps 166000 --loss contrastive --run-name timestral_dhf8_tau03

# code 76227923, from zero, the window of 4,096 values
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name timestral_w4096_align
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --run-name timestral_w4096_tau03

# fast code 0ea3a758: the same command, plus --resume with the switch save. Each run
# stopped right after its 80k save (results/elisa_logs/set_stop_k_80_<run>.log).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name timestral_w4096_align --resume checkpoints/timestral_w4096_align_30k.pth
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --run-name timestral_w4096_tau03 --resume checkpoints/timestral_w4096_tau03_25k.pth

# code fc028619 (a frozen snapshot), from step 0: the reference command plus --sigreg-e 0.1.
# The user stopped the run after step 28,670 (results/timestral_w4096_tau03_sigrege01/loss_parts.txt).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --sigreg-e 0.1 --run-name timestral_w4096_tau03_sigrege01

# code 092c5df1, from step 0: the same loss divided by 4.
# The user stopped the run after its 55k save (results/timestral_w4096_tau03_cw1/stop_50k.md).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 1 --sigreg-e 0.025 --sigreg-h 0.25 --run-name timestral_w4096_tau03_cw1

# code 731e47d3, from step 0: the command of the 1 / 0.025 / 0.25 run plus --tau 2.5.
# Its last stop, 100k, scores 0.8490 GM-MASE and 0.5805 GM-CRPS at the full context
# (results/timestral_w4096_tau25_cw1/stop_100k.md). The run diverges from 75k on, and it
# stopped right after its 100k save. After a reboot of the host on 2026-12-05, the run
# continued from its 35k save with its optimizer states (the files timestral_w4096_tau25_cw1_r2_*).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 1 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --run-name timestral_w4096_tau25_cw1

# code 731e47d3, from step 0: the command of the 1 / 0.025 / 0.25 run plus --dropkey 0.7.
# Its 50k stop scores 0.8290 GM-MASE and 0.5797 GM-CRPS at the full context
# (results/timestral_w4096_tau03_cw1_dk07/stop_50k.md). The run stopped right after its 50k save.
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 1 --sigreg-e 0.025 --sigreg-h 0.25 --dropkey 0.7 --run-name timestral_w4096_tau03_cw1_dk07

# code 151f228f, from step 0: the command of the 1 / 0.025 / 0.25, tau 2.5 run with --contrastive-weight 20.
# The run diverges at 125k: 0.8116 GM-MASE and 0.5873 GM-CRPS at the full context
# (results/timestral_w4096_tau25_cw20/stop_125k.md). It stopped right after its 145k save. After the
# vast.ai account stopped its box on 2026-12-06, the run continued from its 50k save with its
# optimizer states (the files timestral_w4096_tau25_cw20_r2_*).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --run-name timestral_w4096_tau25_cw20

# code f12494bc, from step 0: the command of the weight-20 run plus --ema-schedule constant.
# The run stopped at step 53,508. Its last scored stop, 50k, scores 0.8030 GM-MASE and
# 0.5570 GM-CRPS at the full context (results/timestral_w4096_tau25_cw20_ema_const/stop_50k.md).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --ema-schedule constant --run-name timestral_w4096_tau25_cw20_ema_const

# code f12494bc, from step 0: the command of the weight-20 run plus --ema-tau 0 (no teacher).
# Its last scored stop, 25k, scores 1.6220 GM-MASE and 1.1157 GM-CRPS at the full context
# (results/timestral_w4096_tau25_cw20_ema0/stop_25k.md). The run stopped at step 43,111.
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --ema-tau 0 --run-name timestral_w4096_tau25_cw20_ema0

# code f12494bc, from step 0: the command of the weight-20 run with --contrastive-weight 100 and
# the teacher ramp. Its last scored stop, 125k, scores 0.8116 GM-MASE and 0.5671 GM-CRPS at the
# full context (results/timestral_w4096_tau25_cw100/stop_125k.md). The run stopped at step 145,140,
# right after its 145k save.
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 100 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --run-name timestral_w4096_tau25_cw100

# code 3ca9ebd8, from step 0: the command of the weight-20 run plus --forecast-negatives matched.
# Its last scored stop, 166k, scores 0.8217 GM-MASE and 0.5683 GM-CRPS at the full context
# (results/timestral_w4096_tau25_cw20_matched/stop_166k.md). The run diverges at 125k and at 166k.
# The run trained from 2026-12-08 to 2026-12-09 on cf-513i, to step 166,000.
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --forecast-negatives matched --run-name timestral_w4096_tau25_cw20_matched

# code 3ca9ebd8, from step 0: the command of the matched run plus --representation-pair false
# (the order of the user of 2026-12-09 14:11:55 UTC). Its last scored stop, 166k, scores 0.8135 GM-MASE
# and 0.5575 GM-CRPS at the full context (results/timestral_w4096_tau25_cw20_matched_norep/stop_166k.md).
# The run trained on cf-513j from 2026-12-09 14:41:01 UTC to its last step, 166,000 (2026-12-11 04:56 UTC,
# results/timestral_w4096_tau25_cw20_matched_norep/final_files_check.txt).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --forecast-negatives matched --representation-pair false --run-name timestral_w4096_tau25_cw20_matched_norep

# code 3ca9ebd8, from step 0: the command of the run with no representation pair plus --dropkey 0.25
# (the order of the user of 2026-12-10 12:54:01 UTC).
# The run trained on cf-513k on 2026-12-10, from 13:07:50 UTC to its 50k save (22:09:41 UTC), then on
# cf-513n from its 50k save (--resume). It ended right after its 110k save (2026-12-11 21:21:11 UTC). Its last
# scored stop, 100k, scores 0.8407 GM-MASE and 0.5744 GM-CRPS at the full context
# (results/timestral_w4096_tau25_cw20_matched_norep_dk025/stop_100k.md).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --forecast-negatives matched --representation-pair false --dropkey 0.25 --run-name timestral_w4096_tau25_cw20_matched_norep_dk025

# code 3ca9ebd8, from step 0: the command of the DropKey 0.25 run without --forecast-negatives matched,
# with the default negatives (the order of the user of 2026-12-11 15:19:37 UTC). The run trained on
# cf-513o from 2026-12-11 15:50:27 UTC (results/timestral_w4096_tau25_cw20_norep_dk025/run.env,
# results/timestral_w4096_tau25_cw20_norep_dk025/start_record.txt). It ended right after its 90k save
# (2026-12-12 09:30:22 UTC). Its last scored stop, 75k, scores 0.8261 GM-MASE and 0.5693 GM-CRPS
# at the full context (results/timestral_w4096_tau25_cw20_norep_dk025/stop_75k.md).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --contrastive-weight 20 --sigreg-e 0.025 --sigreg-h 0.25 --tau 2.5 --representation-pair false --dropkey 0.25 --run-name timestral_w4096_tau25_cw20_norep_dk025

# code 8b6a790b, from step 0: the command of the L_align, horizons 1 to 32, window 4,096 run plus
# --covariates --rep-weight 1 --rep-positive constant (the order of the user of 2026-12-10 13:03:38 UTC),
# to its 80k save. Its last scored stop, 75k, scores 0.7954 GM-MASE and 0.5484 GM-CRPS at the full
# context (results/timestral_w4096_align_cov_rep1c/stop_75k.md). The run trained on cf-513m from
# 2026-12-10 15:38:13 UTC to its 80k save (2026-12-11 04:30:54 UTC). The first start, on the code
# b587ca3f, failed (results/timestral_w4096_align_cov_rep1c_fqinf).
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --covariates --rep-weight 1 --rep-positive constant --run-name timestral_w4096_align_cov_rep1c

# code 5642826f, from step 0: L_align on synthetic rows only, window 8,192 (the orders of the user of
# 2026-12-11 11:12:58 to 15:22:20 UTC). The run trains on cf-513q since 2026-12-11 17:00:01 UTC, with the
# stops 10k, 25k, 50k, 75k, 160k, 240k and 320k (results/timestral_w8192_align_rep1c_synth/run.env,
# results/timestral_w8192_align_rep1c_synth/start_record.txt). Its last scored stop, 50k, scores 0.8658 GM-MASE
# and 0.5900 GM-CRPS at the full context of 8,192 values (results/timestral_w8192_align_rep1c_synth/stop_50k.md).
python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant --window 8192 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 0 --steps 320000 --run-name timestral_w8192_align_rep1c_synth
```

- Training settings:
  - Batch size: 256
  - Context: 1,024 values (64 patches of 16 values), or 4,096 values (256 patches) with `--window 4096`
  - Learning rate: 1e-3
  - EMA tau: a linear ramp of the teacher momentum from 0.99995 to 1 over `--steps 166000`
  - Speed of a window 4,096 run with the old code `76227923`: 0.73 steps/s alone on an RTX 5090 (`results/run5/logs/train.log`)
  - Speed with the fast code `0ea3a758`, alone on an RTX 5090, most frequent value in each log: 2.71 steps/s for L_align (`results/run5/logs/train.log`) and 2.67 steps/s for the contrastive loss (`results/run6/logs/train.log`)
- Stopped runs: the same commands with run names `timestral_query_align` and `timestral_query_tau03`, using code with blocks of 1 to 4 patches.
- Scores: at each stop, we train a resblock head and evaluate with B4 on the 97 GIFT-Eval configurations (`results/scores.csv`). Evaluation code:
  - Stopped runs: `f1038995`
  - Runs with horizons 1 to 8: `1080cb66`
  - Window 4,096 runs, at the full window and with `--context 1024`: `76227923` at 10k and 25k, `0ea3a758` at 50k and 75k
  - Runs with a lower weight on SIGReg on e: `fc028619` (the 4 / 0.1 / 1 run) and `092c5df1` (the 1 / 0.025 / 0.25 run) at each stop.
  - Later window 4,096 runs, at each stop (the `SCORE_CODE` line of `results/<run>/score.env`):
    - `731e47d3`: the 1 / 0.025 / 0.25, tau 2.5 run and the DropKey 0.7 run
    - `151f228f`: the weight-20 run
    - `f12494bc`: the constant teacher momentum run, the run with no teacher and the weight-100 run
    - `3ca9ebd8`: the matched run, the run with no representation pair, and the run with no representation pair and DropKey 0.25
    - `8b6a790b`: the L_align run with covariates
- Across `76227923`, `0ea3a758`, `fc028619` and `092c5df1` (the last 2: the same scoring files):
  - `score.py` and `data.py` are the same
  - the head training difference stays within the bf16 rounding (`results/timestral_w4096_tau03_sigrege01/score_code_check.txt`).
- From `0ea3a758` to `3ca9ebd8`, `score.py`, `train_head.py`, `model.py`, `timestral_blocks.py`, `kernels.py` and `data.py` are the same. `loss.py` changes. The scoring uses only 2 definitions of `loss.py`, `pinball` and `QUANTILES`, and these are the same at each code (`results/score_code_check_later.txt`).
- At `8b6a790b`, the scoring files change. With the univariate `score.py` of this code, the 25k scores of L_align at window 4,096 are equal to the stored scores, for all 97 configurations (`results/timestral_w4096_align_cov_rep1c/score_parity_check.txt`).
- Reference scores for dark green (2 seeds), contrastive loss (tau 0.3), no DropKey, and no time-scale embedding: `reports/2026-11-28_reconstruction_head/results/step4_scores.csv`. Timestral-5M reference scores: `results/timestral_refs.csv`.

## Code

- The `--arch timestral` option uses asinh input scaling, a sliding mean, Timestral blocks (RMSNorm, RoPE, attention gate, SwiGLU), our kernel-3 convolution, Timestral normalization, and 21 quantiles.
- Options for individual model components: `--patch-embedding`, `--norm`, `--qk-norm`, `--attn-out-norm`, `--block-norm`, `--ffn`, `--dropout`, `--dropkey`, `--time-scale-embedding`, `--mup`.
- Loss weights: `--sigreg-e` and `--sigreg-h` set the weights of the 2 SIGReg terms (default 1 each). `--contrastive-weight` (code `092c5df1`) sets the weight of the contrastive loss term over all query tokens (default 4).
- `--tau` (code `731e47d3`) sets the temperature of the contrastive fraction and of L_rep (default 0.3 for the contrastive loss, 1 for L_align).
- `--ema-schedule` (code `f12494bc`) sets the schedule of the teacher momentum. The default `ramp` keeps the linear ramp from `--ema-tau` to 1 at the last step. `constant` keeps the momentum at `--ema-tau` at each step. The default keeps the old numbers bit for bit (`results/ema_schedule/checks.txt`). The weight-20 run diverges at 125k, and it stopped right after its 145k save. `timestral_w4096_tau25_cw20_ema_const`, the same command with `--ema-schedule constant`, trained from step 0 on 2026-12-07 and stopped at step 53,508.
- With the contrastive loss and query tokens, the losses CSV logs the 2 positive pairs (code `b805bb0d`): `cos_forecast` and `cos_latent`, the mean cosine of each pair, and `gap_forecast` and `gap_latent`, the split gap of the numerator to its maximum. Code `7b60af6a` adds `l_floor` and `gap_negatives`. `l_floor` is the contrastive loss of the batch with the positive pairs at cosine 1 and each negative at cosine 0. `gap_negatives` is the part of the negatives above that floor (below 0 when the denominator is below its floor). Then `l_joint` = `l_floor` + `gap_forecast` + `gap_latent` + `gap_negatives`. With the default options, the old columns of the losses CSV and the model weights do not change. The step time changes by +0.01 % (`results/fraction_parts/checks.txt`).
- `--representation-pair` (code `7b60af6a`): the default keeps the representation pair. With `false`, the contrastive fraction drops the pair (h_t, h^T_t) from its numerator and from its denominator. Only the run with no representation pair (`timestral_w4096_tau25_cw20_matched_norep`) and the same run plus DropKey 0.25 (`timestral_w4096_tau25_cw20_matched_norep_dk025`) use `false`.
- `--forecast-negatives` (code `656ccc9d`) sets the negatives of the forecast f_t: `forecasts-rows` (the default) or `matched`. The code of the runs gives `forecasts-rows` the name `paper`. Code `656ccc9d` also adds 4 columns to the losses CSV: `k_f` and `k_h`, the pooled counts of the 2 sides (K = `k_f` + `k_h`), and `negatives_f` and `negatives_h`, `l_floor` + `gap_negatives` split by the share of each side in the sum over the negatives. With the default, the old columns of the losses CSV, the weights and the AdamW state do not change (`results/matched_negatives/default_bits.txt`).
- `--covariates` (codes `b587ca3f`, `a6e80a78`, `a6b364f2`, `37127068` and the fix `8b6a790b`): each GiftEvalPretrain draw is one series: its target rows and its past covariate rows. The variate attention reads the rows of a series, and a past covariate row reads no target row. The section "The covariates" of `README.md` gives the rules and the limits. The head of such a backbone trains with `train_head.py --covariates`. The flag needs `--loss align`. With no flag, the batches and the losses do not change, bit for bit.
- `--rep-positive` (code `b587ca3f`): `pair` (the default) keeps the positive cosine of L_rep, the cosine of (h_t, h^T_t). `constant` sets the positive cosine to 1, with no gradient: L_rep pushes the negatives only. `--rep-weight` sets the weight of L_rep (default 0.1, `--loss align` only).
- `--query-tokens` uses learned query vectors: random blocks of 1 to `--forecast-block` patches cover each window. The default block limit is 12.5 % of the window's patches. L_align and the contrastive loss each have one term over all query tokens.
- `--window 4096` trains on rows of 4,096 values. From code `76227923` on, the time attention uses a fused kernel at each window, with the same math (`results/window4096/parity_fused.txt`, `results/window4096/memory_speed_fused.txt`).
- Default settings for all training runs: no DropKey (except the DropKey 0.7 run and the 2 DropKey 0.25 runs), no time-scale embedding, and the resblock reconstruction head.

## Training servers and checkpoints

From 2026-12-02 18:49 UTC on, each server except cf-513b has a Hugging Face read token (`results/elisa_logs/token_r3.log`, `results/timestral_w4096_tau03_sigrege01/elisa_logs/token_cf-513e.log`, `results/timestral_w4096_tau25_cw20/elisa_logs/token_cf-513f.log`). The user (2026-12-02 18:43 UTC): "Give the box a token. We have two tokens on different accounts". The user, on the per-GB data prices: "The data cost is for the machine!!!"

| Server | GPU | Location | Rental cost (USD/h) | Data cost (USD/GB) | Runs |
|---|---|---|---|---|---|
| cf-513 (vast 63561833) | RTX 5090 | South Korea | 0.5044 | 0.0052 | the 2 stopped runs, then L_align, horizons 1 to 8, then L_align, horizons 1 to 32, window 4,096 |
| cf-513b (vast 63711520) | RTX 5090 | Taiwan | 0.6513 | 0.0013 | contrastive loss tau 0.3, horizons 1 to 8, steps 1 to 8,670 |
| cf-513c (vast 63723533) | RTX 5090 | South Korea | 0.5044 | 0.0052 | contrastive loss tau 0.3, horizons 1 to 8, from its 5k save, then contrastive loss tau 0.3, horizons 1 to 32, window 4,096 |
| cf-513e (vast 64029082) | RTX 5090 | Virginia | 0.6167 | 0.0026 | the 4 / 0.1 / 1 run (the weights contrastive loss / SIGReg on e / SIGReg on h), then the 1 / 0.025 / 0.25 run, then the 1 / 0.025 / 0.25, tau 2.5 run, then the 1 / 0.025 / 0.25, DropKey 0.7 run, then the 20 / 0.025 / 0.25, tau 2.5 run to step 52,175 |
| cf-513f (vast 64413922) | RTX 5090 | Norway | 1.0111 | 0.00013 | the 20 / 0.025 / 0.25, tau 2.5 run, from its 50k save to its 145k save, then the constant teacher momentum run (`timestral_w4096_tau25_cw20_ema_const`) from step 0, then the no-teacher run (`timestral_w4096_tau25_cw20_ema0`) from step 0 to step 43,111 |
| cf-513i (vast 64592766) | RTX 5090 | Pennsylvania | 0.6014 | 0.0026 | the weight-100 run (`timestral_w4096_tau25_cw100`) from step 0 to step 145,140, then the weight-20 run with matched negatives (`timestral_w4096_tau25_cw20_matched`) from step 0 |
| cf-513j (vast 64943726) | RTX 4090 | Nevada | 0.4547 | 0.0026 | the weight-20 run with matched negatives and no representation pair (`timestral_w4096_tau25_cw20_matched_norep`) from step 0 to its last step, 166,000, then destroyed (2026-12-11 07:05 UTC) |
| cf-513k (vast 65103309) | RTX 5090 | Washington | 0.7619 | 0.0001 | the run with no representation pair plus DropKey 0.25 (`timestral_w4096_tau25_cw20_matched_norep_dk025`) from step 0 to its 50k save, then destroyed (2026-12-10 23:31 UTC) |
| cf-513l (vast 65103984) | RTX 4090 | Sweden | 0.4676 | 0.0001 | the failed start of the L_align run with covariates (`timestral_w4096_align_cov_rep1c_fqinf`), from step 0 to step 10,000, then destroyed (2026-12-10 14:58 UTC) |
| cf-513m (vast 65111989) | RTX 5090 | California | 0.8409 | 0 | the L_align run with covariates, L_rep weight 1 and a constant positive (`timestral_w4096_align_cov_rep1c`) from step 0 to its 80k save, then destroyed (2026-12-11 05:39 UTC) |
| cf-513n (vast 65262623) | RTX 5090 | Washington | 0.7814 | 0.0001 | the run with no representation pair plus DropKey 0.25 (`timestral_w4096_tau25_cw20_matched_norep_dk025`) from its 50k save to its 110k save, then destroyed (2026-12-11 21:34 UTC) |
| cf-513o (vast 65302361) | RTX 5090 | Bulgaria | 0.606 | 0 | the run with no representation pair, DropKey 0.25 and the default negatives (`timestral_w4096_tau25_cw20_norep_dk025`) from step 0 to its 90k save, then destroyed (2026-12-12 09:34 UTC) |
| cf-513p (vast 65306648) | RTX 6000 Ada | Australia | 0.668 | 0 | the 300-step test of the synthetic-only run (`timestral_w8192_align_rep1c_synth`), then destroyed (2026-12-11 17:05 UTC) |
| cf-513q (vast 65310250) | RTX 5090 | Mexico | 0.548 | 0.0026 | the synthetic-only run (`timestral_w8192_align_rep1c_synth`) from step 0 |

*The cf-513e prices come from `results/timestral_w4096_tau03_sigrege01/elisa_logs/download_rate_cf-513e.log`. The cf-513f prices come from `results/timestral_w4096_tau25_cw20/elisa_logs/rent_cf-513f.log`. The cf-513i rental cost comes from `results/timestral_w4096_tau25_cw100/elisa_logs/rent_cf-513i_m17419.log`, and its data cost from the line of the vast.ai offer 63522177 in `results/timestral_w4096_tau25_cw100/elisa_logs/search_cw100_1434.log`. The last cf-513e step of the 20 / 0.025 / 0.25, tau 2.5 run comes from `results/timestral_w4096_tau25_cw20/elisa_logs/resume_check_timestral_w4096_tau25_cw20_cf-513f.log`. The cf-513j rental cost comes from `results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/rent_cf-513j_m12007.log`, and its data cost from the line of the vast.ai offer 64881718 in `results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/search_norep_1430.log`. The cf-513k rental cost comes from `results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/rent_cf-513k_m147118.log`, and its data cost from the line of the vast.ai offer 47419019 in `results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/search_dk025_1255.log`. The cf-513k destroy time comes from `results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/destroy_cf-513k_65103309.log`. The cf-513j destroy time comes from `results/timestral_w4096_tau25_cw20_matched_norep/elisa_logs/destroy_cf-513j_64943726.log`. The cf-513l rental cost comes from `results/timestral_w4096_align_cov_rep1c_fqinf/elisa_logs/rent_cf-513l.log`, and its data cost from the line of the vast.ai offer 58696538 in `results/timestral_w4096_align_cov_rep1c_fqinf/elisa_logs/search_rep1c_1307.log`. The cf-513m rental cost comes from `results/timestral_w4096_align_cov_rep1c/elisa_logs/rent_cf-513m.log`, and its data cost from the line of the vast.ai offer 52002273 in `results/timestral_w4096_align_cov_rep1c/elisa_logs/search_rep1c_5090_1411.log`. The cf-513m destroy time comes from `results/timestral_w4096_align_cov_rep1c/elisa_logs/destroy_cf-513m_65111989.log`. The cf-513n prices come from `results/timestral_w4096_tau25_cw20_matched_norep_dk025/resume_start_record.txt`, and the cf-513o prices from `results/timestral_w4096_tau25_cw20_norep_dk025/start_record.txt`. The cf-513n destroy time comes from `results/timestral_w4096_tau25_cw20_matched_norep_dk025/elisa_logs/destroy_cf-513n_65262623.log`. The cf-513o destroy time comes from `results/timestral_w4096_tau25_cw20_norep_dk025/elisa_logs/destroy_cf-513o_65302361.log`. The cf-513p prices come from `results/timestral_w8192_align_rep1c_synth/start_record.txt` and `results/timestral_w8192_align_rep1c_synth/elisa_logs/rent_cf-513p_m39576.log`. The cf-513q prices come from `results/timestral_w8192_align_rep1c_synth/start_record.txt`. The cf-513p destroy time comes from `results/timestral_w8192_align_rep1c_synth/elisa_logs/destroy_cf-513p_65306648.log`.*

On S3, `manual/cf_runs/cf-513/<run>/ckpt/` holds each save (MD5 matches ETag). `heads/` holds the resblock head of each scored stop only: for each window 4,096 run, 4 heads for 18 saves (`results/run5/s3_complete_check.txt`). The runs with horizons 1 to 8 keep the optimizer file of each scored save (the S3 pair checks in `results/run3/` and `results/run4/`). The stopped L_align run keeps its 100k optimizer file (`results/s3_pair_check_100k.txt`). For the window 4,096 runs, `ckpt/` keeps the 75k and 80k optimizer files (`results/run5/s3_complete_check.txt`, `results/run6/s3_complete_check.txt`), so a later session can resume from 80k.
