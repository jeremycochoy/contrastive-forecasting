# Scaling laws of the Timestral-backbone runs: the L_align law gives a bigger model almost the same samples

Two fits of the form of Chinchilla describe the head score of the 41 scored runs of #513. The law of each plot,
E + K / x^s, fits one plot alone. The joint law of each loss links 3 plots: the score against the samples, the
model size and the compute. Its form is L(N, D) = E + A / N^alpha + B / D^beta. The models have 0.37M to 18.0M parameters. For
L_align, the joint law gives the samples D ~ N^0.08. Thus a model of 60.9M parameters gets 17 % more samples than a
model of 8.6M parameters. A law with D ~ N fits worse: its largest gap is 7.4 %, against 5.6 %. The contrastive runs
gain almost nothing after 6.4M samples.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit to see its rule.
The scores were read on 2026-12-22 at 12:10 UTC.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the law of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Solid: the law of this plot. Its plateau comes from this plot only. Dashed: the joint law of each loss, with N the
parameters and D the samples. It is the same law in the 3 plots. No fit goes above a stop of its loss. With
D = samples, the GM-MASE law of L_align touches the best stop, 0.7717, and the 40k stop of the 0.37M run. Its largest
gap is 4.4 %, at the 60k stop of the 1.45M run. From C = 7 × 10^14, the K term of the contrastive laws is 0.002 or less.

![GM-MASE and GM-CRPS against the samples, with the law of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

On GM-MASE, the law of this plot stays within 0.3 % of the 4 record stops of L_align. On GM-CRPS, it stays within
0.7 %.
The joint law of L_align shows its largest size, 11.6M, on the samples of the 11.6M runs. Its D term is 0.003 at
5.1M samples, the most samples of these runs. The contrastive joint law touches the stops at 2.6M samples. After 6.4M
samples, its D term is 0.002 or less.

![The score minus E against the model size](plots/score_vs_size_loglog.png)

The size plot shows the score minus E, the plateau of the joint law of L_align. On this axis, the fit of this plot is
a line: the law E + A / N^alpha, with E of the joint law. For each doubling of the model, the line falls by 7.4 % of
the GM-MASE minus E. For the GM-CRPS minus E, it falls by 7.8 %. A size column counts with a weight: the samples of
its longest run over the most samples. The runs of 0.37M, 1.45M and 11.5M saw at most 5.1M samples, at batch 64:
their weight is 0.2. The weight of 6.5M is 1, and the weight of 8.6M is 0.8.

## Samples for a bigger model

At a fixed compute, the joint law of L_align gives the best samples D ~ N^(alpha / beta). For each fixed
alpha / beta, this table gives the largest gap of the law that fits best.

| alpha / beta | 0.05 | 0.1 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| GM-MASE | 5.5 % | 5.7 % | 6.2 % | 6.6 % | 7.4 % | 8.8 % |
| GM-CRPS | 5.4 % | 5.6 % | 6.0 % | 6.4 % | 7.0 % | 8.4 % |

Thus the data prefers a small alpha / beta: the samples grow little with the model. The GM-MASE law of L_align has
alpha / beta = 0.08 and a largest gap of 5.6 %. It is the most careful of the laws that fit about as well.

The next table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples.
The parameters come from the model code of cf, at window 8,192 and patch 16. The last 2 columns use alpha / beta = 1,
for a comparison.

| Width | Layers | Parameters | Samples, alpha / beta 0.08 | D2Z steps at batch 256 | Samples, alpha / beta 1 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 20.0M | 78k | 15M | 60k |
| 192 | 8+8 | 8.6M | 20.5M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 21.0M | 82k | 27M | 107k |
| 256 | 8+8 | 15.3M | 21.4M | 84k | 36M | 142k |
| 320 | 6+6 | 18.0M | 21.7M | 85k | 43M | 167k |
| 320 | 8+8 | 23.8M | 22.2M | 87k | 57M | 222k |
| 384 | 6+6 | 25.9M | 22.4M | 87k | 62M | 241k |
| 384 | 8+8 | 34.3M | 22.9M | 89k | 82M | 319k |
| 512 | 6+6 | 46.0M | 23.4M | 92k | 110M | 428k |
| 512 | 8+8 | 60.9M | 24.0M | 94k | 145M | 567k |

## The laws

| Loss | Score | Joint law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.518 + 0.318 / N^0.134 + 0.0427 / D^1.66 | 5.6 % |
| L_align | GM-CRPS | 0.394 + 0.175 / N^0.158 + 0.0294 / D^1.73 | 5.5 % |
| contrastive loss | GM-MASE | 0.787 + 0.513 / D^2.95 | 0.1 % |
| contrastive loss | GM-CRPS | 0.546 + 0.304 / D^2.95 | 0.2 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.08 to 0.52 fits about as well. Its largest gap is
at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains
from more parameters and more samples.

The law of each plot, E + K / x^s, with its largest gap in parentheses. D is in millions. C is in units of 10^14 with
D = samples, and in units of 10^18 with D = float values.

| Loss | Score | Samples plot | Compute plot, D = samples | Compute plot, D = float values |
|---|---|---|---|---|
| L_align | GM-MASE | 0.766 + 0.0406 / D^1.23 (0.3 %) | 0.736 + 0.0538 / C^0.366 (4.4 %) | 0.749 + 0.0666 / C^0.448 (2.5 %) |
| L_align | GM-CRPS | 0.533 + 0.0172 / D^2.09 (0.7 %) | 0.521 + 0.0219 / C^0.467 (4.0 %) | 0.525 + 0.0331 / C^0.527 (2.3 %) |
| contrastive loss | GM-MASE | 0.788 + 0.895 / D^3.54 (0.0 %) | 0.788 + 1.17 / C^3.54 (0.0 %) | 0.773 + 0.0393 / C^0.857 (1.4 %) |
| contrastive loss | GM-CRPS | 0.547 + 0.551 / D^3.54 (0.0 %) | 0.547 + 0.722 / C^3.54 (0.0 %) | 0.524 + 0.0445 / C^0.62 (0.2 %) |

These laws also use the largest E that fits about as well. For example, E of the GM-MASE law of L_align in the
samples plot can be 0.760 to 0.766.

## Limits of the data

- The size columns differ in their settings. The best run of each of the 0.37M, 1.45M and 11.5M columns uses the
  latent sphere, batch 64 and window 32,768. The 6.5M and 8.6M columns have no run with the latent sphere. Their best
  runs use batch 256 and window 8,192. Thus the envelope mixes the model size with these settings.
- The largest gaps of the joint laws of L_align are at 3 groups of stops. The best stops of the 6.5M and 8.6M
  columns have gaps of 4.9 % to 5.6 %. The 10k stops of the 0.37M and 11.5M runs have gaps of 4.8 % to 5.6 %. The
  60k stop of the 1.45M run has gaps of 5.0 % to 5.6 %. These stops set alpha / beta.
- The fits have no model of more than 11.6M parameters. The runs of 0.37M, 1.45M and 11.5M saw at most 5.1M samples.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps would test the D term of the 11.5M model. From
  5.1M to 27M samples, the joint law expects a gain of 0.003 in GM-MASE. This run waits for the OK of the user.

## The fits

- **Solid, the law of one plot.** Its form is E + K / x^s, and it fits one plot alone. The variable x is the samples
  or the compute. E, K and s are 0 or more: the score can only go down. The law stays at or below every
  stop of its loss. Its largest relative gap to the record stops is the smallest. A record stop (x) is the lowest
  stop of a bin of 0.2 decades. It must be lower than all the bins on its left. A law that can only go down cannot
  follow a higher bin. For each s, the fit is a linear program in E, K and the largest gap.
- **Solid in the size plot.** The line in log-log space of the score minus E, with E of the joint law of L_align. It
  stays at or below the lowest stop of each size column. Its largest weighted gap to these stops is the smallest.
  The weight of a column is the samples of its longest run over the most samples of all the columns.
- **Dashed, the joint law of the loss.** The law stays at or below every stop of its loss. Its largest relative gap
  to the record stops of the 3 plots is the smallest. Each plot shows the lowest value of the law over the other
  variable. The samples plot shows it at the largest N, the size plot at the most samples, the compute plot on the
  line 6 N D = C.
- **The runs of each fit.** L_align: the runs below 15M parameters, from 0.37M to 11.6M. The 7 L_align runs of 18.0M
  are no target of the fits. The user decided it: «we didn't trained any proper good model of this size». 5 of them
  used a constant learning rate. The other 2 are D2Z second stages after 80k steps at a constant rate. Each fit of
  L_align still stays at or below their stops. Contrastive loss: all its runs, which all have 18.0M parameters. Thus
  the contrastive joint law has no size term.
- **The scores of 5 runs come from their run folders.** The file details.json does not have these runs yet. They
  are the runs of 0.37M and 1.45M, and 3 runs of 11.5M parameters. Their scores are the Timestral decode at the full
  window, on the 97 GIFT-Eval configurations.

## Files

- [`timestral_plots.html`](timestral_plots.html): the interactive page, with the training loss in its first tab.
- [`results/joint_laws.txt`](results/joint_laws.txt): the joint laws, the fits that fit about as well, and the law of
  each plot.
- [`results/alpha_beta_profile.csv`](results/alpha_beta_profile.csv): the best fit of L_align at each fixed
  alpha / beta.
- [`results/training_length.csv`](results/training_length.csv): the samples for each model size.
- [`scripts/`](scripts): the code. It reads the run folders in `~/cf_runs/cf-513` on elisa, and writes into
  `~/cf_runs/timestral_curves`. `make_pages.py` makes the page. `plot_timestral_*.py` make the figures.
  `folder_runs.py` reads the scores of the 5 runs that details.json does not have yet. `write_results.py <folder>`
  writes the results.
