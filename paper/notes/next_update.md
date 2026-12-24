# Notes for the next update of the paper

These notes go into the next update of the paper, after the new ablation and the comparison with Timestral.

## The size of a Timestral baseline against our 2 modules

The words of the user, 2026-12-21 19:59:10 UTC (spelling and grammar corrected):

> We believe that 12L is not the proper reference for 6+6L. The reason is that for classification, only the encoder
> part of the latent model is used. Therefore we compare 6L with the 6L of a Timestral 6L. For forecasting in latent
> space, only the 6L forecaster is used. Therefore the proper comparison is 6L with 6L. We postulate that the Timestral
> model ends up doing both tasks in a superposed state, and that as a result a reasonable baseline is closer to the
> size of one of our two modules than to the size of both modules together.
>
> That is the reasoning. Of course we may adjust to 8+8 and review the wording, but the concept is key.

The claim:

- Our model has 2 modules: an encoder and a forecaster. Run C has 6 encoder layers and 6 forecaster layers at the
  width 256.
- A classification reads the encoder only, thus 6 layers.
- Each step of a forecast in the latent space runs the forecaster only, thus 6 layers. The encoder runs once, on the
  context.
- Thus the fair Timestral baseline of each task has the size of one module: 6 layers at the same width. A Timestral
  model of 12 layers has the size of both modules together.
- We postulate that one Timestral model does both tasks in one stack, in a superposed state. Thus a reasonable
  baseline has a size near that of one of our 2 modules.
- The sizes and the words can change (for example 8 + 8 layers). The concept stays.

The data of 2026-12-21: 2 Timestral runs at the width of run C (width 256, 8 heads of 32, window 32,768): 6 layers
(6,917,376 parameters) and 12 layers (12,694,272 parameters), from the timestral-reproduction orchestrator (issue 25 of
jeremycochoy/timestral-reproduction).

## The selection of the architecture on GIFT-Eval

The words of the user, 2026-12-21 23:10:33 UTC (spelling and grammar corrected):

> In the paper, we need to make sure to disclaim that we selected the architecture based on its scores on GIFT-Eval,
> so the result is slightly biased.

The claim:

- We chose the architecture from its scores on GIFT-Eval: run C, then the base model of the ablation from run C,
  [C] + L_rep, [E] and [E+Lrep].
- GIFT-Eval is also the benchmark of the paper. Thus the scores of the chosen model can be a little too good.
- The paper must state this selection and its small bias.

## The norm of a forecast latent in the rollout

The words of the user, 2026-12-22 09:22:30 UTC (spelling and grammar corrected):

> We need to make sure, maybe it is already the case, that we explain this: for the latent forecast, we renormalize
> the norm of the forecast latent when we inject it back during the rollout. We normalize it onto the sphere if the
> model was trained with all latents on the sphere. Otherwise we renormalize it to, I think, the average norm of the
> latents that the encoder generated. Check the code.

The code (score.py `roll_out`, model.py `TimestralBackbone.roll_out` and `with_queries`):

- Each forecast latent goes back into the forecaster as the next latent, at the mean norm of the encoder latents h
  over the real patches of its window. A window with no real patch uses the mean norm over all its patches.
- With the latent sphere, the forecaster puts each latent that it reads on the sphere of radius sqrt(width): the
  latents of the context and the latents that come back. Thus a latent that comes back is on the sphere.
- With no sphere, a latent that comes back has the mean norm of the encoder latents of its window.

## A candidate appendix figure: the small models (the user, 2026-12-23)

> Oh score small models is nice we may want to add to paper as appendix

The figure: `reports/2026-12-01_timestral_backbone/figures_cf513/plots/scores_small_models.png` (script
`plot_scores_by_horizon.py` of that folder). At 3 + 3 layers and the widths 64 and 128, it compares L_align ([S64],
[S128]) with the contrastive loss ([SC64], [SC128b]) at the stops 10k to 80k. At each width, the contrastive loss is
worse at each stop. The heads differ: [S128] has 8 heads of 16, [SC128b] 4 heads of 32.

## The names of the runs in the figures and the texts (the user, 2026-12-23)

The words of the user, 2026-12-23 14:22:00 UTC (spelling and grammar corrected):

> And I see something called Orange. That does not work: Orange is not the name of something. You cannot say it like
> this. No sphere makes sense, but the name of each thing should show what the ablation is made of. Look at the table
> of the ablation if you have a doubt on how to name it.

The words of the user, 2026-12-23 14:24:15 UTC (spelling and grammar corrected):

> It is better to use forecast positive and representation positive instead of forecast pair or representation pair.
> There are lots of representation pairs that are representation negative pairs, so there is ambiguity. That is why I
> say positive: there is only one single positive for the representation.

The rules:

- The name of a run tells what the ablation removes or changes, with the words of the ablation table. Examples: "no
  sphere", "no representation positive", "matched negatives, no representation positive".
- Do not use a colour ("orange", "blue") or a short code ("[BN]") as the name of a run.
- The 2 positives of an InfoNCE fraction are the forecast positive and the representation positive. The flag
  `--representation-pair false` removes the representation positive: its run is "no representation positive".

## The GRU row stays out of the v2 (the user, 2026-12-23)

> Maybe we should simply remove it since it's so bad? [...] Not stopt he run, I mean remove from the paper...

The v2 of the paper has no GRU row (row 6, the GRU patch embedding with the flags of the missing values). At 10k, 20k
and 40k its GM-MASE at context 32,768 is worse than the reference by more than the seed gap, and the gap grows with
each stop. At 80k it has 0.9036 / 0.6372 at the context 32,768, also worse than the reference by more than the seed
gap. The report `reports/2026-12-23_timestral_ablations/` keeps the GRU row with
the other rows, all the runs of cf#513 and the figures.

## The third seed of the contrastive reference (2026-12-24)

> I guess we can do the paper without this one. And update the paper later. (the user, 2026-12-23 14:42:10 UTC)

The v2 of the paper uses seeds 1 and 2 of each reference. Seed 3 of the contrastive reference is now complete. At the
context 32,768 at 80k, seed 3 is between seeds 1 and 2: GM-MASE 0.7728, 0.8164 and 0.7832, GM-CRPS 0.5368, 0.5691
and 0.5559 (seeds 1, 2 and 3). Thus the seed gap of the paper (0.0436 / 0.0323) does not change. With 3 seeds, the
reference mean is 0.7908 / 0.5539 (with 2 seeds: 0.7946 / 0.5529), and no bold mark of the table changes. The report
`reports/2026-12-23_timestral_ablations/` uses the 3 seeds, and `seed_pairs.png` shows them at each stop.
