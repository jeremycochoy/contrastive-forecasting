# The Timestral backbone with latent losses: the hypotheses we tested

At 80,000 steps, our 2 best L_align runs, [F] and [F+Lrep] (width 512, 46.0M parameters, one seed each), score 0.7653 / 0.5300 and 0.7661 / 0.5280 GM-MASE / GM-CRPS at the context 32,768. Their gaps to Timestral 32k with convolution (5.2M parameters, 0.7659 / 0.5283) are −0.0006 / +0.0017 and +0.0002 / −0.0003, within thr. Their GM-CRPS is worse than the 2 Timestral width-256 runs (6.9M and 12.7M parameters) at the 3 contexts (+0.0113 to +0.0224, beyond thr). Our L_align reference [E+Lrep] (11.5M parameters, the mean of 2 seeds ± half their gap) scores 0.7837 ± 0.0120 / 0.5423 ± 0.0086. Its gap to Timestral 32k with convolution is +0.0178 / +0.0140, within its seed gap. Its GM-CRPS is worse than the 2 width-256 runs beyond the seed gap (+0.0275 and +0.0312).

How to read:

- "a / b" is GM-MASE / GM-CRPS over the 97 GIFT-Eval configurations. Lower is better. A score is at the full training window unless the block names a context.
- A stop is a save with a head and a score. 80k is the stop at step 80,000.
- thr (0.0186 / 0.0105) and the seed gap (the highest minus the lowest score of the seeds of a reference) are the noise rules of stage 5.
- A run diverges when its GM-MASE goes more than 0.0186 above its best earlier stop, from 50k on.
- L_align is 2 − 2 × the cosine of the forecast latent f with the teacher latent of the next patch. L_rep applies InfoNCE to each latent h and its teacher latent. The L_align runs of stage 1 (windows 1,024 and 4,096) and the width-320 reference have L_rep 0.1. Each later run with L_rep has weight 1 and no trivial positive: its positive cosine is the constant 1.
- The contrastive loss is one InfoNCE fraction at the temperature tau. Its 2 positives are the forecast positive (the positive of L_align) and the representation positive (the positive of L_rep).
- SIGReg (from LeJEPA) makes the distribution of the patch embeddings e or of the latents h close to a Gaussian. r is the forecast residual.
- The latent sphere scales h and f to the norm sqrt(width). The EMA ramp moves the teacher momentum from 0.99995 to 1 over the run.
- 6 + 6 means 6 encoder layers and 6 forecaster layers.
- The decode makes the forecast from the predicted patch quantiles: our decode or the Timestral decode (stage 5).
- [E+Lrep] is our L_align reference: 6 + 6 layers, width 256, patch 16, the sphere and L_rep (11.5M parameters). [E] has no L_rep. [C] has no L_rep and no sphere. [F] and [F+Lrep] are [E] and [E+Lrep] at width 512 with muP (46.0M). The contrastive reference is the contrastive loss (weight 20, tau 2.5) on the backbone of [E], with the sphere. The width-320 reference is our earlier backbone with L_align (width 320, 6 + 6), the reference of the paper. The glossary of [details.json](details.json) gives the other short names.

## 1. The backbone: is the Timestral backbone better than ours?

### We expected a fair first comparison from forecast blocks of 1 to 4 patches

Refuted as a setup. The L_align run reached 0.8478 / 0.5936 at 100k. Forecast blocks of 1 to 4 patches ("horizons 1 to 4" in the figure) are not the Timestral task. The "advance" decode used the forecast values as the next input.

![](plots/scores_by_term.png)

The runs at the context 1,024 (horizons 1 to 4, 1 to 8 and 1 to 32): the Timestral backbone against our backbone, both at width 320.

### We expected the Timestral backbone to beat the width-320 reference at window 1,024

Confirmed for L_align: 0.8532 / 0.5958 at 100k, against 0.943 / 0.661 for the width-320 reference mean (−0.090 / −0.066, beyond thr). Refuted for the contrastive loss at tau 0.3: its score rises at each stop after 10k, to 1.0851 / 0.7743 at 100k (+0.142 / +0.113 against the mean). It is worse than the width-320 reference from 50k on. The gain is a joint effect: the backbone, the data mix, DropKey and the time-scale embedding changed at once.

![](plots/loss_parts.png)

The weighted loss parts of the window-1,024 and window-4,096 runs.

### We expected window 4,096 to improve the score

Confirmed for L_align: 0.8158 / 0.5529 at 75k, against 0.8445 / 0.5893 at window 1,024 (−0.0287 / −0.0364, beyond thr). The contrastive run (weights 4 / 1 / 1 on the contrastive loss, SIGReg on e and SIGReg on h) diverges at 50k (+0.0215 over its 25k).

![](plots/scores_w4096.png)

The width-320 runs at window 4,096, by loss weights, against our best Timestral-5M training (0.7998 / 0.5407).

### We expected our copy of the Timestral architecture to match the Timestral code

Refuted: an audit found 13 differences. 5 have a measured effect: the patch (stage 6), the forecast blocks at window 32,768 (stage 6), the convolution (stage 1), the decode (stage 5), and the late query tokens (query tokens with no observed value of their series before their block). With the late query tokens, an Adam state reached 7.8e17 at 1k. They are off by default since the fix.

### We expected our 8 + 8 model to match Timestral 8k at window 8,192

Mixed. The 8 + 8 run (patch 16) is within both thr of Timestral 8k with no convolution from 20k to 60k. At 80k its GM-CRPS is worse beyond thr (+0.0020 / +0.0153). It is worse than Timestral 8k with convolution at 80k (+0.0293 / +0.0246, beyond thr).

![](plots/gaps_noconv.png)

Our 11 EMA-ramp runs minus the same-window Timestral run with no convolution, at the context 8,192: the 4 window-8,192 runs (left) and the 7 window-32,768 runs (right).

![](plots/gaps_conv3.png)

The gap of each run to the same-window Timestral run with convolution, the stronger reference.

### We expected our best run to match Timestral at the same width (256)

Refuted at 80k: Timestral w256 6L scores 0.7526 / 0.5148 and 12L 0.7469 / 0.5111. They beat the [E+Lrep] mean in GM-CRPS beyond the seed gap (6L by 0.0275, 12L by 0.0312). Up to 60k, 6L scored about the same as ours. [F] and [F+Lrep] (46.0M) are also worse in GM-CRPS at the 3 contexts (+0.0113 to +0.0224, beyond thr). A note of the user for the paper, 2026-12-21 19:59:10 UTC: «We postulate that timestral model end up doing bth task in a superposed state, and that as a result a resonable baseline is closer to the size of one of our two modules than the size of both moduels together.»

![](plots/scores_base_model.png)

[C], [C+Lrep], [E], the [E+Lrep] mean of 2 seeds and Timestral at width 256, at the 3 contexts.

## 2. The loss: can the contrastive loss match L_align?

### We expected SIGReg on e at 0.1 to prevent the divergence

Open. Through 25k it equals SIGReg on e at 1 (−0.0001 / −0.0032, within thr). The run stopped at step 28,670, before 50k, where its control diverged.

### We expected contrastive weight 1, the other weights divided by 4, to improve the score

Mixed. At 25k and the context 1,024, its GM-CRPS is better than the 4 / 1 / 1 run beyond thr (−0.0127). It diverges at 50k (+0.0189 over its 25k).

![](plots/pull_cw1.png)

The pull on the saves of the weight-1 run. The pull is the gradient that moves the 2 latents of a positive closer. From 10k on, the representation positive takes 73 % to 80 % of the pull.

![](plots/tau_sweep_50k.png)

The tau sweep on the cosines of the 50k save: above tau 2.35, the forecast positive has the larger encoder gradient.

### We expected tau 2.5 to move the gradient to the forecast positive

Mixed. At 25k its GM-CRPS is better than the tau 0.3 control beyond thr (0.5593 against 0.5718). It diverges at 75k (+0.0268 over its 25k), and the forecast cosine still falls after about 5k.

![](plots/loss_changes.png)

The change of each weighted loss part in the tau 2.5 runs (weights 1 and 20).

### We expected DropKey 0.7 to remove the divergence

Mixed, one seed. At 50k, where its control diverged, it stays flat (−0.0055 from 25k to 50k) and its GM-CRPS is better beyond thr (−0.0360). The resume to test a later divergence never ran.

### We expected a 20 times bigger contrastive weight at tau 2.5 to improve the score

Confirmed. At 25k it is better than the tau 2.5 weight-1 run (−0.0225 / −0.0113). Its 75k GM-MASE, 0.7880, is the lowest with our decode in this report. It still diverges at 125k (+0.0236).

![](plots/loss_parts_w4096_weights.png)

The weighted loss parts of the window-4,096 runs. The yellow area is the whole contrastive loss. The floor (the loss value with each positive at cosine 1 and each negative at cosine 0) takes almost all of it.

### We expected weight 100 to improve the score more

Mixed. At 25k it is worse than weight 20 (+0.0259 / +0.0150, beyond thr), with no divergence to 125k. At 100k, the GM-MASE is 0.8490, 0.7981 and 0.8088 for the weights 1, 20 and 100.

### We expected the negatives to dominate the contrastive loss (analysis, no run)

Confirmed in value: the floor is 14.85 of a loss of 14.94. In gradient, the forecast positive gets a pull of 0.18 and a push (the gradient that moves the 2 latents of a negative apart) below 0.01. The push is small because forecast negatives are under 1 % of the negatives.

### We expected matched negatives (each negative of the latent also becomes a negative of the forecast) to give the forecast a push

Mixed. The push on the forecaster rises from 0.006 to 0.457 of the pull. Up to 75k, its scores are not better than the weight-20 run (+0.0192 / +0.0121 at 50k, worse beyond thr). It diverges at 125k, the stop where the weight-20 run diverges, and again at 166k. At 125k its GM-CRPS is better beyond thr (−0.0232).

### We expected a new balance of the pull and the push to improve the training (analysis, no run)

Open. The total pull 0.40 equals the total push 0.40, and the forecast share of the pull is 0.455 at tau 2.5. The next run removed the representation positive. No run tested a separate tau or a coefficient on the positives.

### We expected the matched-negatives run to improve with no representation positive

Confirmed for GM-CRPS: better than the matched-negatives run (its control) beyond thr at 50k, 75k, 125k and 166k (−0.0210 at 50k), never worse beyond thr. Its 25k GM-CRPS, 0.5474, is the lowest with our decode at any stop. It still diverges at 150k.

### We expected DropKey 0.25 to delay the divergence (matched negatives)

Refuted, one seed. No gain to 50k, and it diverges at 100k, 50,000 steps before its control (+0.0344 / +0.0191 against the control at 100k, beyond thr).

### We expected DropKey 0.25 to delay the divergence with the default negatives

Refuted, one seed. It diverges at 50k: +0.0646 over its 25k, 2.5 times the largest rise between 2 stops of the 6 other tau 2.5 runs.

### We expected a defect in the query tokens of the contrastive loss

Refuted: the check passed (a slow recompute of the loss agrees to 4e-7). Horizon 1 holds 6.3 % of the queries and gets 32 times the summed pull of horizon 32, in both losses.

### We expected the contrastive reference (weight 20, tau 2.5) to match L_align at window 32,768 with the sphere

Mixed: a tie by the seed-gap rule. At 80k the contrastive reference (the mean of 3 seeds ± half their gap) scores 0.7908 ± 0.0218 / 0.5539 ± 0.0161, against 0.7773 / 0.5364 for [E] (+0.0135 / +0.0175: the GM-CRPS gap is beyond thr, and both gaps are within the seed gap 0.0436 / 0.0323). With matched negatives and no representation positive it scores 0.7737 / 0.5344.

![](plots/scores_contrastive_sphere.png)

The contrastive runs with the sphere (the reference is the mean of 3 seeds) against the L_align runs ([E+Lrep] is the mean of 2 seeds) at window 32,768.

### We expected the contrastive loss to match L_align at small sizes

Refuted: L_align is better at each small width from 20k on. At 80k: [S64] 0.8909 / 0.6024 against [SC64] 0.9269 / 0.6316, and [S128] 0.8443 / 0.5784 against [SC128b] 0.8941 / 0.6072 (beyond thr). At 10k, [SC64] has the lower GM-MASE (1.0153 against 1.0282).

![](plots/scores_small_models.png)

The 3 + 3 models at the widths 64 and 128. Solid: L_align ([S64], [S64+Lrep], [S128], and [S64-muP-1.45M] with muP). Dashed: the contrastive loss ([SC64], [SC128b]).

### We expected the contrastive reference to keep its score with no representation positive

Confirmed within the seed gap: 0.7714 / 0.5359 at 80k, against the reference 0.7908 ± 0.0218 / 0.5539 ± 0.0161, with a 1,024 GM-CRPS better than the mean (−0.0219, beyond the seed gap at that context, 0.0153).

## 3. The teacher: is the EMA teacher necessary, and can SIGReg replace it?

### We expected a constant teacher momentum to train like the ramp

Open. To 50k the scores are equal (+0.0038 / −0.0009 at 50k, within thr). With the 166k ramp, the averaging span is 23,500 steps at 25k and 28,600 at 50k, against 20,000 for the constant momentum. The constant run stopped at step 53,508.

### We expected the contrastive loss to prevent collapse with no teacher

Refuted. The no-teacher run scores 1.6220 / 1.1157 at 25k (+0.1318 GM-MASE from 10k), with a trivial representation positive (cosine 0.9997).

### We expected the EMA ramp to be necessary (width 192, after 7 runs had a constant momentum by mistake)

Mixed. At 80k the ramp and the constant momentum are within thr (−0.0047 / +0.0034), so these data give no evidence for the ramp at this length. Both ablations agree: a constant momentum is within the seed gap (stage 8).

![](plots/scores_stage2_w8192.png)

The second stages and the width-192 runs at window 8,192, against Timestral 8k and arm 3. A second stage continues the 80k save of a run on synthetic rows only, with real rows added. Our second stages use L_align. Arm 3 is the second stage of Timestral.

### We expected student targets (no teacher) to fail in the ablations

Confirmed. Student targets score 1.7475 / 1.1749 on [E+Lrep] and 1.6978 / 1.1660 on the contrastive reference, against references near 0.78 / 0.54. The EMA teacher is the only part that both ablations confirm.

### We expected SIGReg along the time axis to replace the teacher (cf#528)

Refuted: 1.8044 / 1.3233 at 80k, against 0.8909 / 0.6024 for [S64]. The latent is almost the same for all series at the same patch (cosine 0.9885 at 10k, 0.8805 at 80k).

### We expected SIGReg along the batch axis, as in LeJEPA, to replace the teacher (cf#528)

Refuted: 1.7263 / 1.3266 at 80k. h almost does not change along a series (cosine 0.999 at a lag of 1 patch).

### We expected SIGReg on the forecast residual r to make the no-teacher model learn (cf#528)

Refuted, and defective: r compared h off the sphere with f on the sphere, so the run did not test the term. 1.8014 / 1.2398 at 80k. The scale of h is 2.60 at 5k and 2.38 at 80k.

### We expected r on the sphere to make the no-teacher model learn (cf#528)

Mixed: the only no-teacher run that improves with training, 1.1518 / 0.8199 at 80k. Its GM-CRPS ends better than the seasonal naive (under 1), and its GM-MASE ends worse (over 1). The scale of h grows to 13.1.

![](plots/r_angle.png)

The angle between sphere(h(t+1)) and f(t). 3Sphere (no teacher, r on the sphere) stays near 29 degrees. The EMA-teacher runs end near 50 degrees, the target of SIGReg on r in 3Sphere. [E+Lrep] and [F+Lrep] have one point each, the 80k save, drawn with a small x offset.

### We expected the T and B terms (SIGReg along the time and the batch axes) on sphere(h) to keep the scale of h near 1 (cf#528)

Refuted: 1.5933 / 1.1025 at 80k, and the scale of h falls to 0.0019 with no lower limit.

### We expected r before the sphere, plus SIGReg on f, to replace the teacher (cf#528, 3Clean)

Refuted: 1.7927 / 1.2181 at 80k, at the level of the defective run with r off the sphere. r points almost in the direction of h (cosine of sphere(h) with f: 0.999).

### We expected all terms at coefficient 1 to do better (cf#528)

Refuted. 3Sphere at coefficient 1 scores 1.7034 / 1.1543 at 80k, against 1.1518 / 0.8199 at coefficient 40. 3Clean at coefficient 1 keeps L_align at 2.00: its forecast has a cosine of 0 with its target.

![](plots/lalign1.png)

The coefficient-1 runs against the coefficient-40 runs and [S64]: scores, the scale of h, and 3 cosines.

The user, 2026-12-25 14:26:20 UTC: «Ok so about sigreg alone, always a filaure, right?» The full records are in the [cf#528 report](https://github.com/jeremycochoy/contrastive-forecasting/blob/feature/contrastive-forecasting-528/reports/2026-12-23_sigreg_time_axis/sigreg_time_axis.md).

### «Maybe we should try to add back the stop gradient on the pré sphere 3clean? Or you think that won't prevent mechanically the collapse?» (the user, 2026-12-26 01:42:26 UTC)

Answered, with no run: a stop-gradient on h(t+1) stops L_align from pulling h(t+1) toward f(t). It does not block the easy code by construction. The easy code is the end state of 3Clean: f(t) has the direction of h(t+1) (cosine 0.999), but the score is 1.7927 / 1.2181. h(t+1) and the past patches come from the same encoder, and L_align trains that encoder through the past. In 3Clean, r also got its size from the length gap between h and f. A stop-gradient does not change that. A run of this kind should use 3Sphere.

### A shape-only r (divide r by its own spread before the SIGReg, so that the error has to look Gaussian at any size): «would this aminé have stopped the bad run?» (the user, 2026-12-26 01:49:03 UTC)

Answered, with no run: no, a shape-only SIGReg on r would not have stopped 3Clean. With no size, a very small Gaussian error passes the test, so L_align can make the error very small. A lower limit on the size of r blocks the easy code. Our SIGReg code on fake Gaussian batches of 64 gives 1.28 for a perfect batch, 2.95 at scale 2.4 and 8.98 at scale 12. A length jitter (a random change of the length, with the same direction) of sd 0.3 gives a SIGReg value of 1.43 and an r of 0.09, against the target 0.73 of 3Clean. A jitter of sd 0.62 gives 3.96 and an r of 0.38. Thus the SIGReg weight was mostly too small to stop r from coming from the length gap alone.

## 4. The data: do covariates and synthetic rows help?

### We expected covariates, with L_rep 1 and no trivial positive, to improve L_align

Mixed: a joint effect of 3 flags. At 75k it is better than the window-4,096 L_align baseline (0.7954 / 0.5484, −0.0204 GM-MASE, beyond thr), with the lowest 75k GM-CRPS of all runs. It diverges at 100k (+0.0229).

### We expected the multivariate scoring (each series with its covariates) to give the covariate run the same score as the univariate scoring

Mixed. At 50k the difference is +0.0035 / +0.0016. At 10k, one configuration has a MASE of 54.27 against 0.9545. In it, 5 windows read their leading zeros as padding, and covariate 0 leaks through the variate attention.

### We expected the long term to cause the divergence (analysis, no run)

Mixed. From its best stop to 125k, the GM-MASE of the weight-20 run rises +0.053 (medium) and +0.047 (long). Both rises are beyond the noise of their term (medium 0.0257, long 0.0420, stage 5). The short term also rises beyond its noise (0.0099) in 2 of the 3 runs that we checked. These 3 runs are the weight-20 run, the matched-negatives run and the run with no representation positive.

### We expected L_align to train on synthetic rows only (window 8,192)

Mixed. It scores better (lower) than the Timestral synthetic run at each stop (−0.0965 / −0.0605 at 10k). It stops gaining after 25k and diverges at 120k. The comparison is a joint difference: our head trains on real rows, and the sizes and patches differ.

![](plots/scores_synth_only_w8192.png)

The 2 synthetic-only runs against the Timestral synthetic run.

### We expected the contrastive loss to diverge on synthetic rows too

Refuted: no divergence to 155k («Let's see if it diverge.», the user, 2026-12-12 20:11:24 UTC). The 2 losses tie: within thr at 10k, 50k and 75k (GM-CRPS worse at 25k, +0.0117), and the 80,000 steps after 75k gave no gain.

### We expected a second stage on real and synthetic rows to reach arm 3

Refuted. Our second stages (206 real rows and 50 synthetic rows of 256) stay near 0.81 after 10k, while arm 3 falls to 0.7675 / 0.5282 at 80k (+0.0480 / +0.0312 against our no-L_rep stage, beyond thr).

### We expected covariates to enter the contrastive loss (code only)

Open. A covariate row acts as an h anchor and as keys, never as a forecast anchor. With no covariates the code is bit for bit the same. No run measures the effect.

## 5. The protocol: how we score a backbone

The noise rules of this report:

- thr = 0.0186 GM-MASE / 0.0105 GM-CRPS: the largest gap between 2 seeds of the width-320 backbone at one stop, from 50k to 166k.
- The seed gap of a reference at 80k is its highest score minus its lowest score over its seeds. It is 0.0239 / 0.0173 for [E+Lrep] (2 seeds), and 0.0436 / 0.0323 for the contrastive reference (3 seeds).
- "Beyond the noise" means beyond the seed gap of the reference when the reference has 2 or more seeds. Otherwise it means beyond thr.
- thr is smaller than the seed gaps. Thus a single-seed verdict "beyond thr" can be within the seed noise.
- The noise of each term (the largest seed gap from 50k on): short 0.0099 / 0.0026, medium 0.0257 / 0.0210, long 0.0420 / 0.0324.

A caveat of the user for the paper, 2026-12-21 23:10:33 UTC: «int he paper (to add to not in the paper) we need to make sure to disclaim we selected the architecture based on scoring on gift eval, so it's slightly biased.»

### We expected thr to cover the seed effects of the 2 references

Refuted: the seed gap at 80k is larger than thr for both references (0.0239 / 0.0173 and 0.0436 / 0.0323, against 0.0186 / 0.0105). The 3 bizitobs datasets give about 2/3 of the gap.

![](plots/seed_pairs.png)

The seeds of each reference at each stop, with the seed gap at each stop.

### We expected a D2Z 15k head (15,000 steps, a linear decay of the rate to 0) to score like the default 30k head

Confirmed on one save: the D2Z 15k and D2Z 30k heads are within 0.004 of the default head (2 heads × 2 metrics × 2 contexts = 8 differences). Every later head is D2Z 15k, and the final paper will use D2Z 30k.

### We expected the head recipe to shift 80k scores little

Confirmed within thr: +0.0100 / +0.0066 between the D2Z 15k head and the default head on one 80k save. When 2 scores come from different head recipes, we subtract this difference from their gap.

### We expected the 15k resblock head to score like a 30k head on the final backbone

Confirmed: 0.7717 / 0.5336 (D2Z 15k) against 0.7717 / 0.5315 (30k) on the frozen 80k backbone of [E+Lrep] seed 1. The linear head is far worse (0.9791 / 0.6811).

![](plots/heads_appendix.png)

3 heads on the frozen [E+Lrep] seed 1 80k backbone, by horizon term.

### We expected the Timestral decode to score better than ours

Confirmed: better at all 20 points of the 8k EMA-ramp runs (GM-MASE −0.008 to −0.022). On the width-192 EMA-ramp run at 80k: 0.8132 / 0.5550 against 0.8323 / 0.5687. It is the default since 2026-12-16. Thus the later gaps to Timestral do not come from our old decode.

## 6. Long windows: the window 32,768, the patch, the width and the forecast blocks

### We expected our model at the Timestral width (192) to match Timestral 8k

Mixed. The width-192 EMA-ramp run with the Timestral decode is +0.0064 / +0.0134 against Timestral 8k at 80k: GM-MASE within thr at each stop, GM-CRPS within thr to 40k and beyond at 60k and 80k. With the head-recipe correction, the 80k gaps are −0.0036 / +0.0068 (within both thr).

![](plots/scores_l_align.png)

The L_align runs of the windows 1,024 to 32,768 up to 2026-12-18, with phase 2 and Timestral 8k. The runs from 2026-12-20 on are not in it.

### We expected a second phase at window 32,768 to improve the model

Refuted: phase 2 ends worse than it starts (+0.0536 / +0.1173 at the context 8,192). It is a joint effect of the window, the batch, the blocks and a second warmup: no run tests one change alone.

### We expected patch 32, as in Timestral, to beat patch 16

Refuted for our model: patch 16 is better to 40k (patch 32 +0.029 / +0.023 at 20k), and the 2 tie at 80k (+0.007 / +0.000).

![](plots/scores_p32.png)

The patch-32 and patch-16 runs at the windows 8,192 and 32,768.

### We expected window 32,768 at batch 64 to score close to Timestral 32k

Refuted with 4,096-value forecast blocks: at 80k the first window-32,768 run is worse than Timestral 32k by 0.1086 / 0.0692 (0.8798 / 0.6002 against 0.7712 / 0.5310).

### We expected patch 16 and width 256 to improve the 80k GM-MASE at window 32,768

Mixed. Before the 80k scores, we set this rule: a change helps when its 80k GM-MASE is lower than the first window-32,768 run by more than thr. Both pass: [A] (patch 16) −0.0294 and [B] (width 256) −0.0188. But [B] passes by 0.0002, and the [A] GM-CRPS is worse beyond thr (+0.0152).

### We expected the forecast-block rule (the longest block is 1/8 of the window, 4,096 values at window 32,768) to cause the worse scores at window 32,768

Confirmed (one seed, 2 flags changed). [C] with 1,024-value blocks scores 0.7915 at 80k and the context 8,192. This is under 0.82, the limit that we set before the run. It matches the 8 + 8 run, our best window-8,192 run (−0.0173 / −0.0057, within thr).

![](plots/block1024_80k.png)

The 80k scores with 1,024-value forecast blocks against the 4,096-value runs.

### We expected window 32,768 to keep the score of the 8 + 8 run, with 1,024-value blocks

Confirmed: [R32] (the 8 + 8 run at window 32,768) ties with the 8 + 8 run at 80k and the context 8,192 (+0.0023 / −0.0022, within thr).

### We expected patch 32 to match patch 16 with 1,024-value blocks

Refuted: [D] is worse than [C] beyond both thr at the context 8,192 (+0.0389 / +0.0180). The 1,024-value blocks help at patch 32 too (−0.0361 / −0.0327 against [B] at 8,192).

### We expected L_rep to help [C]

Confirmed for GM-CRPS: beyond thr at 10k, 40k and 60k (−0.0249 at 40k), and −0.0102 / −0.0103 at 80k (within). GM-MASE is within thr at each stop. [C] is also the cheapest base. The user, 2026-12-21 13:13:24 UTC: «Nice, [C] Is cheaper than [R32] and better in perf, Thats great. I understand it's due to more layers being slower than just wider, because we have a nice kernel for speedup.»

## 7. The sphere

### We expected the latent sphere to give the best possible performance

Mixed. [E] against [C]: the GM-CRPS is better beyond thr at 40k and 60k, and within at 80k (−0.0076 / −0.0100). [E+Lrep] against [C+Lrep]: within thr at each stop. In the contrastive ablation, the row with no sphere is within the seed gap (0.7767 / 0.5453). Every `--arch timestral` run before 2026-12-21 trained with no sphere, because the Timestral preset disabled it.

### «Did we adjust also the diameter of the spehre when we change size?» (the user, 2026-12-26 19:14:54 UTC)

Answered: the radius is sqrt(width) at every width (16 at width 256, 8 at width 64). Depth does not change it, and muP does not scale it. SIGReg reads e and h before the sphere and asks each coordinate for a variance of 1, the scale of the sphere, at every width. The SIGReg weight has no width factor. An expert found a factor sqrt(width) in the SIGReg value and proposed a correction. The user kept the spec (2026-12-22 11:49:56 UTC: «This is a study to compare two runs. Changin more add confounding factors.»). The user's note, 12:10:46 UTC: «Keep somewher ein note that maybe it make sense to adjust the sigreg coefficeint when the dimension change because the sphere change size. But we won't do it now because it takes a lot of time for a very small change.»

## 8. The ablations: which parts of the recipe matter?

Confirmed parts of [E+Lrep] at 80k (worse beyond the seed gap when replaced, one seed for each row):

- the EMA teacher (student targets 1.7475 / 1.1749)
- the Timestral patch embedding (GRU 0.9036 / 0.6372)
- the Timestral normalisation (EWMA 0.8831 / 0.6241)
- mixup (no mixup 0.8090 / 0.5585, GM-MASE only)
- no dropout (dropout 0.8123 / 0.5505, GM-MASE only)

Each other part is within the seed gap. These parts are forked ARMA, crossfade, the sphere, the convolution and no DropKey. They also include SIGReg on e, on h or both, L_rep and the EMA ramp. Both L_rep verdicts hold because of the sphere: L_rep improves [C], which has no sphere (stage 6), and with the sphere the gap of [E+Lrep] to [E] is within the seed gap. The 10k gains of the rows no forked ARMA, DropKey 0.1, no SIGReg on e, no SIGReg on h and no SIGReg at all are gone at 40k or 80k. In the contrastive ablation, only student targets are worse beyond the gap (1.6978 / 1.1660). The tables are in the [ablation report](../2026-12-23_timestral_ablations/timestral_ablations.md).

![](plots/dots_ablation_lalign_mase.png)

Each L_align ablation at 80k, against the reference seeds and their gap.

![](plots/dots_ablation_contrastive_mase.png)

Each contrastive ablation at 80k, against the reference seeds and their gap.

## 9. Scaling: width, depth, muP and the scaling laws

### We expected width 128 to beat width 64 at 3 + 3 layers

Confirmed: [S128] scores 0.8443 / 0.5784 at 80k, against 0.8909 / 0.6024 for [S64] (−0.0466 / −0.0240, beyond thr).

### We expected width 512 with muP to beat [E] and [E+Lrep]

Refuted at 80k: [F] 0.7653 / 0.5300 against [E] 0.7773 / 0.5364, and [F+Lrep] 0.7661 / 0.5280 against the [E+Lrep] mean 0.7837 / 0.5423, all within the noise. The scaling law predicted a GM-MASE of 0.741 to 0.754 at 46.0M parameters. L_rep at width 512 is within thr at the 3 contexts ([F+Lrep] minus [F]: +0.0008 / −0.0020 at 32,768). The user, 2026-12-23 01:37:38 UTC: «They was supposed to show me if  sphere/l rep is worth it.» Against the [E+Lrep] mean, the [F+Lrep] GM-MASE is −0.0176 at 32,768, −0.0193 at 8,192 and −0.0177 at 1,024. Only the gain at 1,024 is beyond the seed gap of its context (0.0074, against 0.0239 at 32,768 and 0.0227 at 8,192). Both runs are worse than the 2 Timestral width-256 runs in GM-CRPS at the 3 contexts (stage 1).

![](plots/scores_scaling_F.png)

[F] and [F+Lrep] (width 512, muP based on [E]) against [E] and the [E+Lrep] mean of 2 seeds.

### We expected 9 + 9 layers with Depth-muP to reach the prediction of the law at 18M parameters

Refuted: [L9-Fixed] (17.0M) scores 0.7744 / 0.5353 at 130k, 2.0 % / 1.0 % above the joint law (0.7595 / 0.5299). The prediction was 0.760 to 0.765 GM-MASE. At 130k, against the [E+Lrep] mean at 80k, it is −0.0093 / −0.0070, within the seed gap. Its GM-CRPS is flat from 20k to 80k (0.5428 to 0.5442) and falls at 130k. Its muP base is the shape of [E] and [E+Lrep] (width 256, 6 layers).

![](plots/l9fixed_scores.png)

[L9-Fixed] against the [E+Lrep] mean of 2 seeds at the 3 contexts. The [L9-Fixed] 130k stop compares with the [E+Lrep] mean at 80k.

### We expected CompleteP to beat Depth-muP at 9 + 9 layers

Open: no CompleteP run exists.

### We expected L_rep to help [S64]

Mixed: better at 10k (−0.0293 / −0.0130, medium and long terms), equal at 80k (0.8896 / 0.6052 against 0.8909 / 0.6024, within thr).

![](plots/small_runs.png)

[S64], [S64+Lrep], [S128] and [S64-muP-1.45M], by stop and horizon term.

### We expected [S64], pushed with muP to width 128 (1.45M parameters), to beat [S128]

Refuted: worse at 80k at all 3 contexts (+0.0194 / +0.0132 at 32,768, beyond thr), with a worse short term at each stop (+0.024 to +0.031 GM-MASE). Its best stop is 40k (0.8617 / 0.5888). On the size plot, [S64] is on the fitted line (+0.03 % GM-MASE, 0.00 % GM-CRPS). The best stops of [S64-muP-1.45M] are 3.6 % and 6.2 % above the line at 1.45M, against 1.6 % and 4.3 % for [S128]. The long-term GM-MASE of [S64-muP-1.45M] is better than [S128] from 10k to 40k (−0.026 to −0.038), and its medium-term GM-MASE at 20k and 40k (−0.039 and −0.038).

![](plots/size_loglog_mup.png)

Score against model size, with each stop of [S64-muP-1.45M], [S128], [E+Lrep] and [L9-Fixed] ringed.

### We expected one law to fit score against size and score against compute

Mixed. For each metric, the joint law of L_align is one law of the size N (the parameters, in millions) and of the samples D (in millions). These laws fit the record stops (the lowest stop of each bin of 0.2 decades, when it is lower than the bins on its left) within 5.3 %. Along N: GM-MASE 0.655 + 0.189/N^0.208, GM-CRPS 0.526 + 0.032/N^0.71. Doubling N cuts the part above the plateau by 13.4 % (GM-MASE) and by 38.9 % (GM-CRPS). The data do not set the plateau or the data term: one 10k stop moved the GM-MASE plateau from 0.734 to 0.655. The contrastive loss has its own joint law, GM-MASE 0.630 + 0.232/N^0.217 + 1.78/D^6.66, with larger gaps (4.85 % on the size plot, 8.35 % with the compute plot). This supports the user: «I suspect L align and L contrastive have slightly different law.» (2026-12-21 12:07:44 UTC)

### We expected the law to tell how long to train bigger models

Refuted for GM-MASE. The law gives D ~ N^0.011, so a bigger model needs almost the same number of samples: 20.4M samples (80k D2Z steps at batch 256) at 6.5M parameters, and 20.9M (82k steps) at 60.9M parameters. With alpha / beta at 1, 60.9M would need 145M samples (567k steps): the answer depends on the fit. At 46.0M the law predicted 0.741 to 0.754, and [F] gives 0.7653: the runs at 17.0M and 46.0M gain less than the law. For GM-CRPS the runs agree with the law. The samples table is in details.json (key `tables.samples_for_size`).

The fits and figures are in the [scaling-law report](https://github.com/jeremycochoy/contrastive-forecasting/blob/experiments/reports/2026-12-21_timestral_scaling_laws/timestral_scaling_laws.md).

## 10. Open hypotheses

Each quote is the user, verbatim, with the UTC time.

«I suspect that the EMA is a cofactor hard to adjust for depth.» (2026-12-26 19:14:54) Open: no run tests the EMA together with depth. The facts about it:

- The ramp follows `--steps`: the momentum goes from 0.99995 to 1.0 over the run. Thus [L9-Fixed] ramps over 130,000 steps and [E+Lrep] over 80,000, and no run separates the depth from the ramp length.
- The [L9-Fixed] GM-CRPS is flat from 20k to 80k (stage 9).
- A constant momentum 0.99995 is within the noise of the ramp at 80k in 3 pairs (stages 3 and 8).
- Training with no teacher fails at every size tested: the 2 ablations, the width-320 run, and all cf#528 runs (stage 3).
- The width runs [F] and [F+Lrep] use the same ramp and the same 80,000 steps as [E]. Their GM-CRPS falls at each stop to 80k (from 40k to 80k: 0.5370 to 0.5300 for [F], 0.5373 to 0.5280 for [F+Lrep]).
- The user also asked «And the EMA schedule is correct. Right?» (2026-12-21 13:58:15). All runs from 2026-12-16 on carry `emaramp`. Only the 2 constant-momentum ablation rows keep 0.99995.

«We though that pushing the 3+3 with muP will give better perf, but unfortunately it didn't.» (2026-12-26 19:14:54) The data are in stage 9. Open: the attention heads differ ([S64-muP-1.45M] has 4 heads of 32, [S128] has 8 heads of 16). The question «However, muP doesn't change any coef if we would pick 8 heads of 16, right?» (2026-12-25 14:47:37) has no answer.

«So in practice cmpleteP isn't better thna muP then ?» (2026-12-25 14:29:56) Open: no CompleteP run exists (stage 9).

«Keep also somewher ein some notes that I suspect for best scaling, we should take the small L_Align model that did way better than expected on our scaling law, and start from a muPDepth or COmpleteP from this one, then scale back to our usual size and confirm it's better, then scale higher to unseen size.» (2026-12-22 12:11:47) Open: [S64-muP-1.45M] was the first step, and it failed (stage 9).

The paper model (`--arch ours`) keeps its own muP rule: the muP width rules plus each branch × base layers / layers. It may equal CompleteP except the AdamW epsilon of the blocks (not checked). «Is it relevant for the V2 of the paper?» (2026-12-24 22:54:31) No answer.

Untested remarks of the log-log session, 2026-12-21: «However I don't know how to link GM mase and CRPS> I'm sure they are somehow weakly linked. (not the run, but the optimums)» (11:56:38), and «score vs copue is very interesting. It seams contrastive focus on CPRS space whereas L-Align focus on MASE space.» (15:58:19)

«It seams like the negative are too strong and destabilize the convergence of the latent. :'(» (2026-12-12 20:00:23) Open: no test.

«I suspect both contrastive loss / representation loss are responsible for the divergence. However, they are also responsaible for low loss early.» (2026-12-14 09:45:58) Open: an expert proposed 4 checks to find which loss part causes the rise of the medium and long terms. None of them ran.

«If it works, we may want to try the 1/2(a+b) just in case, but I think it won't hcnage much.» (2026-12-09 14:12:24) Then «Hum... But I'm not sure if a+b is worth it, it may be a wast of money/compute no?» (2026-12-10 12:24:23) Not run: one InfoNCE fraction for each positive.

«Idea for later : tzu=tzu0 take (1-alpah) where alpha is the schedule of Ema. Of course multiplied byvtzu0 so that initial is current 2.5» and «No it should fall toward + infinity» (2026-12-14 17:28:11 and 17:39:10) Not run: a tau that follows the EMA schedule.

«If I was to change the tau in the denominator and make it go toward infinity, basically all gradient would go toward the forecast term? Or theoriczl question» (2026-12-14 16:54:19) and «Would this means I at the limit get lalign?» (17:21:54) Answered: the limit gives the gradient of L_align at a scale 1/(2 tau), with no L_rep.

«Keep in todo list: redo a tau 2.5 that was our lowest run, on 80k, with D2Z, on 8k window (like the timestral we did at 256 batch).» (2026-12-14 19:13:40) Not run. A contrastive second stage is also not run.

The default forecast block stays at 1/8 of the window: only a run with `--forecast-block` gets 1,024-value blocks. «We will fix it later.» (2026-12-17 11:33:16)

«Has the latent rollout been tested in the last version with timestrsl, since query token cn already query quite far?» and «And did we tried smart combination like uerying vs lqtent rollit qnd looking at both together.» (2026-12-22 21:11:58 and 21:13:14) No answer.

The next cf#528 run (3Sphere with a larger weight on the r term, all else equal) waits for the user.

The cf#528 follow-ups wait for the user: the contrastive loss with no EMA teacher, and one head and one score on the save at step 0.

«Could you replace range by some sort of confidence interval, like maybe 80%? Cause we have a very bad seed...» (2026-12-24 18:11:06) The dots figures of stage 8 give the certainty that a run is worse, from 100,000 draws. The curves figures of the ablation report still show the range of the seeds.

«Wrong, TImestral training use 50%  believe. check what is hapenning on the repo!» (2026-12-01 19:24:25) Then «Ok maybe it's this, I don't know.» (19:25:12) The 80 / 10 / 10 reading of the data card stayed.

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
| Dropout in the fused kernels (the ablation row with dropout) | 0.34 steps/s (slow path) | 2.92 steps/s |

A Timestral step is 247 ms at the same shape. Each change gave the same results within the tolerance of its test. The head-size-64 kernels for [F] missed the target. From head size 32 to 64, the attention time of 4 heads rises 1.8 times (37.5 to 67.5 ms). The target was a rise of 10 % at most.

### Cost

The 70 vast.ai instances cost 1,515.99 USD: GPU 1,154.32, disk 109.82, download 244.36, upload 7.48. The overhead factor (the real cost over the listed USD/h × the busy hours) is 1.39: price 1.20 × time 1.16. The estimate rule since then: listed USD/h × run hours × 1.2, plus downloaded GB × USD/GB.

### Mistakes with an effect on the results

- All runs before 2026-12-15 had width 320, against 192 for Timestral.
- Every `--arch timestral` run before 2026-12-21 had no latent sphere: the preset disabled it.
- 7 runs of 2026-12-11 to 12-16 had a constant EMA momentum with no decision of the user. The measured effect at width 192 is within thr at 80k.
- The first window-32,768 runs trained forecast blocks of up to 4,096 values, against 1,024 for Timestral.
- With the missing-value rules, the late query tokens made an Adam state reach 7.8e17. They are off by default since the fix.
- Scores before 2026-12-16 used our decode, which understates the models by 0.008 to 0.022 GM-MASE.
- The first cf#528 run put SIGReg along the time axis, but LeJEPA applies it over the batch. The cf#528 run with SIGReg on r compared h off the sphere with f on the sphere.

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
