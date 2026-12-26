# The Timestral backbone with latent losses: the hypotheses we tested

At 80,000 steps, our best L_align run ([E+Lrep], 2 seeds) scores 0.7837 ± 0.0120 GM-MASE / 0.5423 ± 0.0086 GM-CRPS at the context 32,768. Timestral 32k with convolution scores 0.7659 / 0.5283, so our gap of +0.0178 / +0.0140 is within the seed gap (0.0239 / 0.0173).

How to read: "a / b" is GM-MASE / GM-CRPS over the 97 GIFT-Eval configurations, lower is better. A score is at the full training window unless the block names a context. "thr" and "seed gap" are the noise rules of stage 5. The short names ([C], [E+Lrep], blue, dark green) are in the glossary of [details.json](details.json).

## 1. The backbone: is the Timestral backbone better than ours?

### We expected a fair first comparison from blocks of 1 to 4 patches

Refuted as a setup. The L_align run reached 0.8478 / 0.5936 at 100k, but blocks of 1 to 4 patches are not the Timestral task, and the "advance" decode fed values back.

![](plots/scores_by_term.png)

The first runs at the context 1,024: the Timestral backbone against our backbone, both at width 320.

### We expected the Timestral backbone to beat our backbone (dark green) at window 1,024

Confirmed for L_align: 0.8532 / 0.5958 at 100k, against 0.943 / 0.661 for the dark green mean (−0.090 / −0.066, beyond thr). Refuted for the contrastive loss at tau 0.3: 1.0851 / 0.7743 at 100k (+0.142 / +0.113), worse at each stop after 10k. The gain is a joint effect: the backbone, the data mix, DropKey and the time-scale embedding changed at once.

![](plots/loss_parts.png)

The weighted loss parts of the window-1,024 and window-4,096 runs.

### We expected window 4,096 to improve the score

Confirmed for L_align: 0.8158 / 0.5529 at 75k, against 0.8445 / 0.5893 at window 1,024 (−0.0287 / −0.0364, beyond thr). The contrastive run (the 4 / 1 / 1 weights) diverges at 50k (+0.0215 over its 25k).

![](plots/scores_w4096.png)

The width-320 runs at window 4,096, by loss weights, against our best Timestral-5M training (0.7998 / 0.5407).

### We expected no other difference with the Timestral architecture

Refuted: an audit found 13 differences. The 2 with a measured effect are the late query tokens (an Adam state of 7.8e17 at 1k, off by default since the fix) and the decode (stage 5).

### We expected our 8 + 8 model to match Timestral 8k at window 8,192

Mixed. [Red] is within both thr of Timestral with no convolution from 20k to 60k (+0.0020 / +0.0153 at 80k). It is worse than Timestral with convolution at 80k (+0.0293 / +0.0246, beyond thr).

![](plots/gaps_noconv.png)

The gap of each window-8,192 run to Timestral 8k with no convolution.

![](plots/gaps_conv3.png)

The gap of each run to the same-window Timestral run with convolution, the stronger reference.

### We expected our best run to match Timestral at the same width (256)

Refuted at 80k: Timestral w256 6L scores 0.7526 / 0.5148 and 12L 0.7469 / 0.5111. They beat our best run in GM-CRPS beyond the seed gap (6L by 0.019, 12L by 0.023 against [E+Lrep] seed 1). Up to 60k, 6L was level with ours.

![](plots/scores_base_model.png)

[C], [C+Lrep], [E], [E+Lrep] and Timestral at width 256, at the 3 contexts.

## 2. The loss: can the contrastive loss match L_align?

### We expected SIGReg on e at 0.1 to tame the divergence

Open. Through 25k it equals SIGReg on e at 1 (−0.0001 / −0.0032, within thr). The run stopped at step 28,670, before 50k, where its control diverged.

### We expected contrastive weight 1, the other weights divided by 4, to help

Mixed. At 25k and the context 1,024, its GM-CRPS is better than the 4 / 1 / 1 run beyond thr (−0.0127). It diverges at 50k (+0.0189 over its 25k).

![](plots/pull_cw1.png)

The pull on the saves of the weight-1 run: the representation pair takes 73 % to 80 % of the pull from 10k on.

![](plots/tau_sweep_50k.png)

The tau sweep on the 50k cosines: above tau 2.35 the forecast pair has the larger encoder gradient.

### We expected tau 2.5 to move the gradient to the forecast pair

Mixed. At 25k its GM-CRPS is better than the tau 0.3 control beyond thr (0.5593 against 0.5718). It diverges at 75k (+0.0268 over its 25k), and the forecast cosine still falls after about 5k.

![](plots/loss_changes.png)

The change of each weighted loss part in the tau 2.5 runs (weights 1 and 20).

### We expected DropKey 0.7 to remove the divergence

Mixed, one seed. At 50k, where its control diverged, it stays flat (−0.0055 from 25k to 50k) and its GM-CRPS is better beyond thr (−0.0360). The resume to test a later divergence never ran.

### We expected a 20 times bigger contrastive weight at tau 2.5 to help

Confirmed. At 25k it is better than the tau 2.5 weight-1 run (−0.0225 / −0.0113), and its 75k GM-MASE, 0.7880, is the lowest with our decode in this report. It still diverges at 125k (+0.0236).

![](plots/loss_parts_w4096_weights.png)

The weighted loss parts of the window-4,096 runs: the floor takes almost all the value.

### We expected weight 100 to help more

Mixed. At 25k it is worse than weight 20 (+0.0259 / +0.0150, beyond thr), with no divergence to 125k. The weight sweep at 100k gives 0.8490 / 0.7981 / 0.8088 for the weights 1 / 20 / 100.

### We expected the negatives to dominate the contrastive loss (analysis, no run)

Confirmed in value: the floor is 14.85 of a loss of 14.94. In gradient, the forecast pair gets a pull of 0.18 and a push below 0.01, because forecast negatives are under 1 % of the negatives.

### We expected matched negatives to give the forecast a push

Mixed. The push on the forecaster rises from 0.006 to 0.457 of the pull, and the divergence is delayed (GM-CRPS −0.0232 at 125k, beyond thr). The scores to 75k do not gain (+0.0192 / +0.0121 at 50k, worse).

### We expected a rebalance of pull and push to help (analysis, no run)

Open. The total pull 0.40 equals the total push 0.40, and the forecast share of the pull is 0.455 at tau 2.5. The pick was to remove the representation pair, not a new tau or coefficient.

### We expected the run to improve without the representation positive

Confirmed for GM-CRPS: better than its matched control beyond thr at 50k, 75k, 125k and 166k (−0.0210 at 50k), never worse beyond thr. Its 25k GM-CRPS, 0.5474, is the lowest with our decode at any stop. It still diverges at 150k.

### We expected DropKey 0.25 to fight the divergence (matched negatives)

Refuted, one seed. No gain to 50k, and it diverges at 100k, 50,000 steps before its control (+0.0344 / +0.0191 against the control at 100k, beyond thr).

### We expected the same with the default negatives

Refuted, one seed. It diverges at 50k: +0.0646 over its 25k, 2.5 times the largest rise between 2 stops of the 6 other tau 2.5 runs.

### We expected a defect in the query tokens of the contrastive loss

Refuted: the check passed (a slow recompute of the loss agrees to 4e-7). Horizon 1 holds 6.3 % of the queries and gets 32 times the summed pull of horizon 32, in both losses.

### We expected the good contrastive recipe to hold at window 32,768 with the sphere

Mixed: a tie. Blue scores 0.7728 / 0.5368 and orange 0.7737 / 0.5344 at 80k, against 0.7773 / 0.5364 for [E] (within thr).

![](plots/scores_contrastive_sphere.png)

The contrastive runs with the sphere against the L_align runs at window 32,768.

### We expected the contrastive loss to hold at small sizes

Refuted: L_align is better at each small width and each stop. At 80k: [S64] 0.8909 / 0.6024 against [SC64] 0.9269 / 0.6316, and [S128] 0.8443 / 0.5784 against [SC128b] 0.8941 / 0.6072 (beyond thr).

![](plots/scores_small_models.png)

The 3 + 3 models at the widths 64 and 128: L_align (solid) against the contrastive loss (dashed).

### We expected blue not to need the representation positive

Confirmed within the seed gap: 0.7714 / 0.5359 at 80k, against the reference 0.7908 ± 0.0218 / 0.5539 ± 0.0161, with a 1,024 GM-CRPS better than seed 1 (−0.0120).

## 3. The teacher: is the EMA teacher necessary, and can SIGReg replace it?

### We expected a constant teacher momentum to train like the ramp

Open. To 50k the scores are equal (+0.0038 / −0.0009 at 50k, within thr). With the 166k ramp, the 2 schedules differ little before about 133k.

### We expected the contrastive loss to prevent collapse with no teacher

Refuted. The no-teacher run scores 1.6220 / 1.1157 at 25k (+0.1318 GM-MASE from 10k), with a trivial representation pair (cosine 0.9997).

### We expected the EMA ramp to be necessary (width 192, after the fixed-EMA mistake)

Mixed. At 80k the ramp and the fixed momentum are within thr (−0.0047 / +0.0034), so these data give no evidence for the ramp at this length. Both ablations agree: a constant momentum is within the seed gap (stage 8).

![](plots/scores_stage2_w8192.png)

The second stages and the width-192 runs at window 8,192, against Timestral 8k and arm 3.

### We expected student targets (no teacher) to fail in the ablations

Confirmed. Student targets score 1.7475 / 1.1749 on [E+Lrep] and 1.6978 / 1.1660 on the contrastive reference, against references near 0.78 / 0.54. The EMA teacher is the only part that both ablations confirm.

### We expected SIGReg along the time axis to replace the teacher (cf#528)

Refuted: 1.8044 / 1.3233 at 80k, against 0.8909 / 0.6024 for [S64]. The latent is almost the same for all series at the same patch (cosine 0.9885).

### We expected SIGReg along the batch axis to work, as LeJEPA (cf#528)

Refuted: 1.7263 / 1.3266 at 80k. h almost does not change along a series (cosine 0.999 at a lag of 1 patch).

### We expected SIGReg on the forecast residual r to force learning (cf#528)

Refuted, and defective: r read h off the sphere, so the run did not test the term. 1.8014 / 1.2398 at 80k, and the scale of h grew to 2.47.

### We expected r on the sphere to fix it (cf#528)

Mixed: the only no-teacher run that improves with training, 1.1518 / 0.8199 at 80k. Its GM-CRPS ends below the seasonal naive, its GM-MASE does not, and the scale of h runs to 13.1.

![](plots/r_angle.png)

The angle between sphere(h(t+1)) and f(t): the run stays near 29 degrees, the teacher runs end near the 50-degree target.

### We expected the T and B terms on sphere(h) to hold the scale (cf#528)

Refuted: 1.5933 / 1.1025 at 80k, and the scale of h falls to 0.0019 with no floor.

### We expected r before the sphere, plus SIGReg on f, to work (cf#528, 3Clean)

Refuted: 1.7927 / 1.2181 at 80k, at the level of the defective run 3. r points almost in the direction of h (cosine of sphere(h) with f: 0.999).

### We expected all terms at coefficient 1 to do better (cf#528)

Refuted. 3Sphere at coefficient 1 scores 1.7034 / 1.1543 at 80k, against 1.1518 / 0.8199 at coefficient 40. 3Clean at coefficient 1 keeps L_align at 2.00, a blind forecast.

![](plots/lalign1.png)

The coefficient-1 runs against the coefficient-40 runs and [S64]: scores, the scale of h, and 3 cosines.

The user, 2026-12-25 14:26:20 UTC: «Ok so about sigreg alone, always a filaure, right?» The full records are in the [cf#528 report](https://github.com/jeremycochoy/contrastive-forecasting/blob/feature/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/sigreg_time_axis.md).

## 4. The data: do covariates and synthetic rows help?

### We expected covariates, with L_rep 1 and a constant positive, to help L_align

Mixed: a joint effect of 3 flags. At 75k it is better than the window-4,096 L_align baseline (0.7954 / 0.5484, −0.0204 GM-MASE, beyond thr), with the lowest 75k GM-CRPS of all runs. It diverges at 100k (+0.0229).

### We expected the multivariate protocol to score the covariate run the same

Mixed. At 50k the difference is +0.0035 / +0.0016. At 10k, one configuration has a MASE of 54.27 against 0.9545: 5 windows read their leading zeros as padding, and covariate 0 leaks through the variate attention.

### We expected the long scales to drive the divergence (analysis, no run)

Mixed. From its best stop to 125k, the weight-20 run rises +0.053 (medium) and +0.047 (long), beyond the term noise. The short term also rises beyond its noise in 2 of the 3 runs.

### We expected L_align to train on synthetic rows only (window 8,192)

Mixed. It is below the Timestral synthetic run at each stop (−0.0965 / −0.0605 at 10k). It stops gaining after 25k and diverges at 120k. The comparison is a joint difference: our head trains on real rows, and the sizes and patches differ.

![](plots/scores_synth_only_w8192.png)

The 2 synthetic-only runs against the Timestral synthetic run.

### We expected the contrastive loss to differ on synthetic rows

Refuted: the 2 losses tie. Within thr at 10k, 50k and 75k (GM-CRPS worse at 25k, +0.0117), and the 80,000 steps after 75k gave no gain.

### We expected a second stage on real rows to reach arm 3

Refuted. Our second stages stay near 0.81 after 10k, while arm 3 falls to 0.7675 / 0.5282 at 80k (+0.0480 / +0.0312 against our no-L_rep stage, beyond thr).

### We expected covariates to enter the contrastive loss (code only)

Open. A covariate row acts as an h anchor and as keys, never as a forecast anchor. With no covariates the code is bit for bit the same. No run measures the effect.

## 5. The protocol: how we score a backbone

The noise rules of this report:

- thr = 0.0186 GM-MASE / 0.0105 GM-CRPS: the largest gap between 2 seeds of the width-320 backbone at one stop, from 50k to 166k.
- The seed gap of a reference at 80k: 0.0239 / 0.0173 for [E+Lrep] (2 seeds), and 0.0436 / 0.0323 for the contrastive reference (3 seeds).
- "Beyond the noise" means beyond the seed gap of the reference when the reference has 2 or more seeds. Otherwise it means beyond thr.

### We expected the eval noise thr to cover seed effects

Refuted: the seed gap at 80k is larger than thr for both references (0.0239 / 0.0173 and 0.0436 / 0.0323, against 0.0186 / 0.0105). The 3 bizitobs datasets give about 2/3 of the gap.

![](plots/seed_pairs.png)

The seeds of each reference at each stop, with the seed gap at each stop.

### We expected a D2Z 15k head to score like the classic 30k head

Confirmed on one save: all 8 differences are within 0.004. Every later head is D2Z 15k, and the final paper will use 30k.

### We expected the head recipe to shift 80k scores little

Confirmed within thr: +0.0100 / +0.0066 between the D2Z 15k head and the default head on one 80k save. Gaps across head recipes subtract this difference.

### We expected the 15k resblock head to hold on the final backbone

Confirmed: 0.7717 / 0.5336 (D2Z 15k) against 0.7717 / 0.5315 (30k) on the frozen [E+Lrep] 80k backbone. The linear head is far worse (0.9791 / 0.6811).

![](plots/heads_appendix.png)

3 heads on the frozen [E+Lrep] 80k backbone, by horizon term.

### We expected the Timestral decode to score better than ours

Confirmed: better at all 20 points of the 8k EMA-ramp runs (GM-MASE −0.008 to −0.022). On [Navy] at 80k: 0.8132 / 0.5550 against 0.8323 / 0.5687. It is the default since 2026-12-16, so the remaining gap to Timestral is the model, not the decode.

## 6. Long windows: the window 32,768, the patch, the width and the forecast blocks

### We expected our model at the Timestral width (192) to close the gap

Refuted. At 80k the gap to Timestral 8k is +0.0302 / +0.0237, and +0.0202 / +0.0171 after the head-recipe correction (beyond thr).

![](plots/scores_l_align.png)

The L_align runs at window 8,192 and the phase-2 run at window 32,768.

### We expected a second phase at window 32,768 to improve the model

Refuted: phase 2 ends worse than it starts (+0.0536 / +0.1173 at the context 8,192). It is a joint effect of the window, the batch, the blocks and a second warmup: no run tests one change alone.

### We expected patch 32, as Timestral

Refuted for our model: patch 16 is better to 40k (patch 32 +0.029 / +0.023 at 20k), and the 2 tie at 80k (+0.007 / +0.000).

![](plots/scores_p32.png)

The patch-32 and patch-16 runs at the windows 8,192 and 32,768.

### We expected window 32,768 at batch 64 to train like window 8,192

Refuted with 4,096-value forecast blocks: about 0.10 GM-MASE behind Timestral 32k at 80k (0.8798 / 0.6002 against 0.7712 / 0.5310).

### We expected patch 16 and width 256 to help at window 32,768

Mixed. By the preset rule both help ([A] −0.0294 GM-MASE and [B] −0.0188 against [Run 1]), but [B] passes the rule by 0.0002, and the [A] GM-CRPS is worse beyond thr (+0.0152).

### We expected the forecast-block rule to cause the window-32,768 loss

Confirmed (one seed, 2 flags changed). [C] with 1,024-value blocks scores 0.7915 at 80k and the context 8,192, under the preset limit of 0.82, and matches our best window-8,192 run (−0.0173 / −0.0057 against [Red], within thr).

![](plots/block1024_80k.png)

The 80k scores with 1,024-value forecast blocks against the 4,096-value runs.

### We expected window 32,768 to cost nothing on [Red], with 1,024-value blocks

Confirmed: [R32] ties with [Red] at 80k (+0.0023 / −0.0022, within thr).

### We expected patch 32 to work with 1,024-value blocks

Refuted: [D] is worse than [C] beyond both thr (+0.0389 / +0.0180). The 1,024-value blocks help at patch 32 too (−0.036 against [B]).

### We expected L_rep to help [C]

Confirmed for GM-CRPS: beyond thr at 10k, 40k and 60k (−0.0249 at 40k), and −0.0102 / −0.0103 at 80k (within). GM-MASE is within thr at each stop.

## 7. The sphere

### We expected the latent sphere to give the best possible performance

Mixed. [E] against [C]: the GM-CRPS is better beyond thr at 40k and 60k, and within at 80k (−0.0076 / −0.0100). [E+Lrep] against [C+Lrep]: within thr at each stop. In the contrastive ablation, no sphere is within the seed gap (0.7767 / 0.5453). Every run before 2026-12-21 trained with no sphere: the Timestral preset had turned it off.

### «Did we adjust also the diameter of the spehre when we change size?» (the user, 2026-12-26 19:14:54 UTC)

Answered: the radius is sqrt(width) at every width (16 at width 256, 8 at width 64), so each coordinate keeps a size near 1. Depth does not change it, and muP does not scale it. The SIGReg target is N(0, 1/width), but the SIGReg weight has no width factor, and the planned sqrt(2) factor at width 512 was not applied.

## 8. The ablations: which parts of the recipe matter?

Confirmed parts of [E+Lrep] at 80k (worse beyond the seed gap when replaced): the EMA teacher (student targets 1.7475 / 1.1749), the Timestral patch embedding (GRU 0.9036 / 0.6372), the Timestral normalisation (EWMA 0.8831 / 0.6241), mixup (0.8090 / 0.5585) and no dropout (0.8123 / 0.5505). Each other part is within the seed gap: forked ARMA, crossfade, the sphere, the convolution, no DropKey, SIGReg on e, on h or both, L_rep, and the EMA ramp. In the contrastive ablation, only student targets are worse beyond the gap (1.6978 / 1.1660). The tables are in the [ablation report](../2026-12-23_timestral_ablations/timestral_ablations.md).

![](plots/dots_ablation_lalign_mase.png)

Each L_align ablation at 80k, against the reference seeds and their gap.

![](plots/dots_ablation_contrastive_mase.png)

Each contrastive ablation at 80k, against the reference seeds and their gap.

## 9. Scaling: width, depth, muP and the scaling laws

### We expected width 128 to beat width 64 at 3 + 3 layers

Confirmed: [S128] scores 0.8443 / 0.5784 at 80k, against 0.8909 / 0.6024 for [S64] (−0.0466 / −0.0240, beyond thr).

### We expected width 512 with muP to beat [E] and [E+Lrep]

Refuted at 80k: [F] 0.7653 / 0.5300 against [E] 0.7773 / 0.5364, and [F+Lrep] 0.7661 / 0.5280 against [E+Lrep] 0.7717 / 0.5336, all within the noise. The law predicted 0.736 to 0.754 GM-MASE at 46.0M.

![](plots/scores_scaling_F.png)

[F] and [F+Lrep] (width 512, muP based on [E]) against [E] and [E+Lrep].

### We expected 9 + 9 layers with muP depth to reach the 18M prediction

Refuted, and the recipe was wrong: [L9] used a CompleteP branch scale, not Depth-muP. At 130k it scores 0.7959 / 0.5426: +0.0242 GM-MASE against [E+Lrep] seed 1 at 80k (0.0003 above seed 2), and 4.8 % above the law.

### We expected the Depth-muP fix to beat [L9] and [E+Lrep]

Confirmed against [L9]: −0.0215 / −0.0073 at 130k, GM-MASE beyond thr. Refuted against [E+Lrep]: +0.0027 / +0.0017 against the 80k reference (within), and the [L9-Fixed] GM-CRPS is flat from 20k to 80k (0.5428 to 0.5442) while [E+Lrep] keeps falling.

![](plots/l9fixed_scores.png)

[L9-Fixed] against [L9] and [E+Lrep] at the 3 contexts.

### We expected CompleteP to be the alternative to test

Open: [L9-CompleteP] never ran. [L9] equals the CompleteP recipe except the block eps, and it is worse than Depth-muP beyond thr.

### We expected L_rep to help [S64]

Mixed: better at 10k (−0.0293 / −0.0130, medium and long terms), equal at 80k (0.8896 / 0.6052 against 0.8909 / 0.6024, within thr).

![](plots/small_runs.png)

[S64], [S64+Lrep], [S128] and [S64-muP-1.45M], by stop and horizon term.

### We expected the muP push of [S64] to 1.45M to beat [S128]

Refuted: worse at 80k at all 3 contexts (+0.0194 / +0.0132 at 32,768, beyond thr), with a worse short term at each stop. Its best stop is 40k (0.8617 / 0.5888).

![](plots/size_loglog_mup.png)

Score against model size, with each stop of [S64-muP-1.45M], [S128], [E+Lrep] and [L9-Fixed] ringed.

### We expected one law to fit score against size and score against compute

Mixed. The L_align joint laws fit the record stops within 5.3 %: GM-MASE 0.655 + 0.189/N^0.208 (doubling N gives −13.4 %), GM-CRPS 0.526 + 0.032/N^0.71 (−38.9 %). The data fix neither the plateau nor the data term: one 10k stop moved the plateau from 0.741 to 0.656.

### We expected the law to tell how long to train bigger models

Refuted for GM-MASE: the law gives D ~ N^0.011, so a bigger model needs almost the same samples, but the runs at 17.0M and 46.0M gain less than the law (0.736 to 0.754 predicted at 46.0M, [F] gives 0.7653). For GM-CRPS the runs agree with the law.

The fits and figures are in the [scaling-law report](https://github.com/jeremycochoy/contrastive-forecasting/blob/feature/contrastive-forecasting-513-scaling-laws/reports/2026-12-21_timestral_scaling_laws/timestral_scaling_laws.md).

## 10. Open hypotheses

Each quote is the user, verbatim, with the UTC time.

«I suspect that the EMA is a cofactor hard to adjust for depth.» (2026-12-26 19:14:54) Open: no run tests the EMA together with depth. The facts that bear on it:

- The ramp follows `--steps`: the momentum goes from 0.99995 to 1.0 over the run. Thus [L9-Fixed] ramps over 130,000 steps and [E+Lrep] over 80,000, and no run separates the depth from the ramp length.
- The [L9-Fixed] GM-CRPS is flat from 20k to 80k while [E+Lrep] keeps falling (stage 9).
- A constant momentum 0.99995 is within the noise of the ramp at 80k in 3 pairs (stages 3 and 8).
- No teacher fails at every size tested: the 2 ablations, the width-320 run, and all cf#528 runs (stage 3).
- The width runs [F] and [F+Lrep] use the same ramp and the same 80,000 steps as [E], and width transferred well.

«We though that pushing the 3+3 with muP will give better perf, but unfortunately it didn't.» (2026-12-26 19:14:54) The data are in stage 9. Open: the head layout differs (4 heads of 32 against 8 heads of 16 in [S128]), and the question «However, muP doesn't change any coef if we would pick 8 heads of 16, right?» (2026-12-25 14:47:37) has no answer.

«So in practice cmpleteP isn't better thna muP then ?» (2026-12-25 14:29:56) Open: only the [L9] proxy exists (stage 9).

«Keep also somewher ein some notes that I suspect for best scaling, we should take the small L_Align model that did way better than expected on our scaling law, and start from a muPDepth or COmpleteP from this one, then scale back to our usual size and confirm it's better, then scale higher to unseen size.» (2026-12-22 12:11:47) Open: [S64-muP-1.45M] was the first step, and it failed (stage 9).

«It seams like the negative are too strong and destabilize the convergence of the latent. :'(» (2026-12-12 20:00:23) Open: no test.

«I suspect both contrastive loss / representation loss are responsible for the divergence. However, they are also responsaible for low loss early.» (2026-12-14 09:45:58) Open: the 4 checks that the reviewer proposed never ran.

«Idea for later : tzu=tzu0 take (1-alpah) where alpha is the schedule of Ema. Of course multiplied byvtzu0 so that initial is current 2.5» and «No it should fall toward + infinity» (2026-12-14 17:28:11 and 17:39:10) Not run: a tau that follows the EMA schedule.

«Has the latent rollout been tested in the last version with timestrsl, since query token cn already query quite far?» and «And did we tried smart combination like uerying vs lqtent rollit qnd looking at both together.» (2026-12-22 21:11:58 and 21:13:14) No answer.

«Maybe we should try to add back the stop gradient on the pré sphere 3clean? Or you think that won't prevent mechanically the collapse?» (2026-12-26 01:42:26) No answer (cf#528).

«Shape only: divide r by its own spread before the SIGReg. The error then has to look Gaussian, but at any size. => would this aminé have stopped the bad run?» (2026-12-26 01:49:03) No answer (cf#528).

## 11. Details

The setup facts (model sizes, data mixes, schedules, heads, decodes, contexts, metrics, stop rules), the glossary, the full list of mistakes and the long tables are in [details.json](details.json).

### Speed

| Work | Before | After |
|---|---|---|
| The fast code, window 4,096 | 0.73 steps/s | 2.71 steps/s |
| The profile and 5 changes: one L_align step, 256 rows of 8,192 | 1,006 ms | 495 ms |
| The same, contrastive | 1,464 ms | 639 ms |
| One head step | 227 ms | 153 ms |
| The attention of 8 heads of 24, one step | 144.0 ms (torch) | 21.7 ms |
| Dropout in the fused kernels (ablation row 10) | 0.34 steps/s (slow path) | 2.92 steps/s |

A Timestral step is 247 ms at the same shape. Each change kept the same numbers within its gate. The head-size-64 kernels for [F] missed the target: the time doubles with the head size (37.5 to 67.5 ms), against a wanted 10 %.

### Cost

The 70 vast.ai instances cost 1,515.99 USD: GPU 1,154.32, disk 109.82, download 244.36, upload 7.48. The overhead factor is 1.39 (price 1.20 × time 1.16). The estimate rule since then: listed USD/h × run hours × 1.2, plus downloaded GB × USD/GB.

### Mistakes with an effect on the results

- All runs before 2026-12-15 had width 320, against 192 for Timestral.
- Every `--arch timestral` run before 2026-12-21 had no latent sphere: the preset turned it off.
- 7 runs of 2026-12-11 to 12-16 had a fixed EMA momentum with no decision of the user. The measured effect at width 192 is within thr at 80k.
- The first window-32,768 runs trained forecast blocks of up to 4,096 values, against 1,024 for Timestral.
- [L9] used a CompleteP branch scale in place of Depth-muP.
- The late query tokens broke the Adam state under the missing-value rules. They are off by default since the fix.
- Scores before 2026-12-16 used our decode, which understates the models by 0.008 to 0.022 GM-MASE.
- cf#528 run 1 put SIGReg along the time axis, but LeJEPA applies it over the batch. Run 3 compared h off the sphere with f on the sphere.

The full list is in details.json (key `mistakes_and_fixes`).

### Data checks

![](plots/data_check_w8192_p16.png)

The first batch of the patch-16 window-8,192 runs.

![](plots/data_check_w32768_p32.png)

The first batch of the patch-32 window-32,768 runs.

![](plots/data_check_w8192_d192h8.png)

The first batch of the width-192 window-8,192 run.

![](plots/data_check.png)

The first batch of the first run.
