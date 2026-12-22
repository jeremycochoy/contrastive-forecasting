# Scaling laws of the Timestral-backbone runs: the L_align law gives a bigger model almost the same samples

One Chinchilla law for each loss links 3 plots of the head score of the 41 scored runs of #513. The plots show the
score against the samples, the model size and the compute. The models have 0.37M to 18.0M parameters. For L_align,
the law gives the samples D ~ N^0.07. Thus a model of 60.9M parameters gets 15 % more samples than a model of 8.6M
parameters. A law with D ~ N fits worse: its largest gap is 7.1 %, against 5.4 %. The contrastive runs gain almost
nothing after 6.4M samples.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit line to see its rule.
The scores were read on 2026-12-22 at 00:42 UTC.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the line of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Dashed: the joint law of each loss, L(N, D) = E + A / N^alpha + B / D^beta, with N the parameters and D the samples.
It is the same law in the 3 plots. Solid: the line of this plot only. No line and no law goes above a stop of its
loss. In the compute plot, the line of L_align falls about as fast on GM-MASE (C^-0.052) as on GM-CRPS (C^-0.050).
The line of the contrastive loss falls faster on GM-CRPS (C^-0.037) than on GM-MASE (C^-0.020).

![GM-MASE and GM-CRPS against the samples, with the line of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

The contrastive law touches the stops at 2.6M samples. Then it becomes flat: after 6.4M samples, its D term is 0.002
or less. The L_align law shows its largest size, 11.6M, on the samples of the 11.6M runs. After 5.1M samples, the D
term of the L_align law is also 0.002 or less.

![The score minus E against the model size](plots/score_vs_size_loglog.png)

The size plot shows the score minus E, the plateau of the law of L_align. For each doubling of the model, the line
of this plot falls by 8.3 % of the GM-MASE minus E. For the GM-CRPS minus E, it falls by 7.8 %. A size column counts
with a weight: the samples of its longest run over the most samples. The runs of 0.37M, 1.45M and 11.5M saw at most
5.1M samples, at batch 64: their weight is 0.2. The weight of 6.5M is 1, and the weight of 8.6M is 0.8.

## Samples for a bigger model

At a fixed compute, the law of L_align gives the best samples D ~ N^(alpha / beta). For each fixed alpha / beta, this
table gives the largest gap of the law that fits best.

| alpha / beta | 0.05 | 0.1 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| GM-MASE | 5.3 % | 5.5 % | 6.0 % | 6.4 % | 7.1 % | 8.6 % |
| GM-CRPS | 5.4 % | 5.6 % | 6.0 % | 6.4 % | 7.0 % | 8.4 % |

Thus the data prefers a small alpha / beta: the samples grow little with the model. The GM-MASE law of L_align has
alpha / beta = 0.07 and a largest gap of 5.4 %. It is the most careful of the laws that fit about as well.

The next table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples.
The parameters come from the model code of cf, at window 8,192 and patch 16. The last 2 columns use alpha / beta = 1,
for a comparison.

| Width | Layers | Parameters | Samples, alpha / beta 0.07 | D2Z steps at batch 256 | Samples, alpha / beta 1 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 20.1M | 78k | 15M | 60k |
| 192 | 8+8 | 8.6M | 20.5M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 20.9M | 82k | 27M | 107k |
| 256 | 8+8 | 15.3M | 21.3M | 83k | 36M | 142k |
| 320 | 6+6 | 18.0M | 21.6M | 84k | 43M | 167k |
| 320 | 8+8 | 23.8M | 22.0M | 86k | 57M | 222k |
| 384 | 6+6 | 25.9M | 22.2M | 87k | 62M | 241k |
| 384 | 8+8 | 34.3M | 22.6M | 88k | 82M | 319k |
| 512 | 6+6 | 46.0M | 23.1M | 90k | 110M | 428k |
| 512 | 8+8 | 60.9M | 23.5M | 92k | 145M | 567k |

## The laws

| Loss | Score | Law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.550 + 0.288 / N^0.151 + 0.0338 / D^2.12 | 5.4 % |
| L_align | GM-CRPS | 0.394 + 0.175 / N^0.158 + 0.0294 / D^1.73 | 5.5 % |
| contrastive loss | GM-MASE | 0.787 + 0.513 / D^2.95 | 0.1 % |
| contrastive loss | GM-CRPS | 0.546 + 0.304 / D^2.95 | 0.2 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.07 to 0.55 fits about as well. Its largest gap is
at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains
from more parameters and more samples.

## Limits of the data

- The size columns differ in their settings. The best run of each of the 0.37M, 1.45M and 11.5M columns uses the
  latent sphere, batch 64 and window 32,768. The 6.5M and 8.6M columns have no run with the latent sphere. Their best
  runs use batch 256 and window 8,192. Thus the envelope mixes the model size with these settings.
- The largest gaps of the L_align laws are at the best stops of the 6.5M and 8.6M columns (4.9 % to 5.5 %). The
  10k stops of the 0.37M and 11.5M runs have gaps of 5.4 % to 5.5 %. These stops set alpha / beta.
- The fits have no model of more than 11.6M parameters. The runs of 0.37M, 1.45M and 11.5M saw at most 5.1M samples.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps would test the D term of the 11.5M model. From
  5.1M to 27M samples, the law expects a gain of 0.001 in GM-MASE. This run waits for the OK of the user.

## The fits

- **Solid, the line of one plot.** In log-log space, the line stays at or below every stop of its loss, and its
  slope is 0 or less. Its largest gap to the record stops is the smallest. A record stop (x) is the lowest stop of a
  bin of 0.2 decades. It must be lower than all the bins on its left. A line that can only go down cannot follow a
  higher bin.
- **Dashed, the joint law of the loss.** The law stays at or below every stop of its loss. Its largest relative gap
  to the record stops of the 3 plots is the smallest. Each plot shows the lowest value of the law over the other
  variable. The samples plot shows it at the largest N, the size plot at the most samples, the compute plot on the
  line 6 N D = C.
- **The runs of each fit.** L_align: the runs below 15M parameters, from 0.37M to 11.6M. The 7 L_align runs of 18.0M
  are no target of the fits. The user decided it: «we didn't trained any proper good model of this size». 5 of them
  used a constant learning rate. The other 2 are D2Z second stages after 80k steps at a constant rate. Each fit of
  L_align still stays at or below their stops. Contrastive loss: all its runs, which all have 18.0M parameters. Thus
  the contrastive law has no size term.
- **The scores of 5 runs come from their run folders.** The file details.json does not have these runs yet. They
  are the runs of 0.37M and 1.45M, and 3 runs of 11.5M parameters. Their scores are the Timestral decode at the full
  window, on the 97 GIFT-Eval configurations.
- **The weight of a size column.** The weight is the samples of the longest run of the column over the most samples
  of all the columns.

## Files

- [`timestral_plots.html`](timestral_plots.html): the interactive page, with the training loss in its first tab.
- [`results/joint_laws.txt`](results/joint_laws.txt): the laws, the fits that fit about as well, and the lines of
  the samples plot.
- [`results/alpha_beta_profile.csv`](results/alpha_beta_profile.csv): the best fit of L_align at each fixed
  alpha / beta.
- [`results/training_length.csv`](results/training_length.csv): the samples for each model size.
- [`scripts/`](scripts): the code. It reads the run folders in `~/cf_runs/cf-513` on elisa, and writes into
  `~/cf_runs/timestral_curves`. `make_pages.py` makes the page. `plot_timestral_*.py` make the figures.
  `folder_runs.py` reads the scores of the 5 runs that details.json does not have yet. `write_results.py <folder>`
  writes the results.
