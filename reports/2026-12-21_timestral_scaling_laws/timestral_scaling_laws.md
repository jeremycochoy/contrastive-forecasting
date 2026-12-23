# Scaling laws of the Timestral-backbone runs: the L_align law gives a bigger model almost the same samples

Two fits of the form of Chinchilla describe the head score of the 65 scored runs of #513. The law of each plot,
E + K / x^s, fits one plot alone. The joint law of L_align has the form L(N, D) = E + A / N^alpha + B / D^beta. It fits
2 plots: the score against the model size N, and the score against the compute C = 6 N D. D is the samples. The
samples plot gives it no input, because no large model has a long run yet. The user set this rule.

For L_align, the joint law gives the compute-optimal samples D ~ N^0.13 for GM-MASE, and D ~ N^0.06 for GM-CRPS. Thus
a bigger model needs almost the same samples. For GM-MASE, a model of 17.0M parameters (width 256, 9+9 layers) is
compute-optimal at 66k steps of batch 64. The 11.5M model is compute-optimal at 63k steps. The contrastive runs have
no joint law of 2 plots yet. At each plateau E, their compute plot falls faster than their size plot.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit to see its rule.
The scores were read on 2026-12-23 at 01:32 UTC.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the law of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Solid: the law of this plot. Its plateau comes from this plot only. Dashed: the joint law of each loss, at its lowest
value for each C. With D = samples, the GM-MASE joint law of L_align lies on the law of this plot. It touches the 40k
stop of the 0.37M run and the 40k stop of the ablation run with no SIGReg (0.7781). Its largest gap is 4.7 %, at the
60k stop of the 1.45M run. Each fit stays at or below every stop of its loss. The pale runs are the 18.0M runs of each
loss. They use old settings, and no fit targets them.

![GM-MASE and GM-CRPS against the samples, with the law of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

On GM-MASE, the law of this plot stays within 1.0 % of the record stops of L_align. On GM-CRPS, it stays within
0.6 %. The 10k stop of the ablation run with no SIGReg, 0.8076, is a new record. The dashed L_align curve is the joint
law along the compute-optimal line: at each C, the model size with the lowest law. This plot gives the joint law no
input. Stops below this curve come from larger models with the same samples, which used more compute.

![The score minus E against the model size](plots/score_vs_size_loglog.png)

The size plot shows the score minus E, the plateau of the joint law of L_align. On this axis, the law
E + A' / N^alpha is a straight line. The solid line is the fit of this plot with the same E. The dashed joint law lies
on it. For each doubling of the model, the line falls by 26 % of the GM-MASE minus E. For the GM-CRPS minus E, it
falls by 28 %. A size column counts with a weight: the samples of its longest run over the most samples. The runs of 0.37M, 1.45M
and 11.5M saw at most 5.1M samples, at batch 64: their weight is 0.2. The weight of 6.5M is 1, and the weight of 8.6M
is 0.8. The 46.0M runs have their 10k stops only: their weight is 0.025.

![The training loss of each run against the samples, colored by the best GM-MASE of the run](plots/train_loss_loglog.png)

The training loss of the 24 contrastive runs and of the 41 L_align runs. The color gives the best GM-MASE of the run,
and a diamond marks the stop with that score.

## Samples for a bigger model

At a fixed compute, the joint law of L_align gives the best samples D ~ N^(alpha / beta). One law has one plateau E
for both plots, and E sets alpha / beta. This table gives the largest gap of each plot at each E, for GM-MASE.

| E | 0.71 | 0.72 | 0.73 | 0.74 | 0.75 | 0.76 |
|---|---|---|---|---|---|---|
| Size plot | 3.4 % | 3.4 % | 3.5 % | 3.7 % | 3.9 % | 4.1 % |
| Compute plot | 4.5 % | 4.5 % | 4.6 % | 4.8 % | 5.1 % | 5.8 % |
| alpha / beta | 0.03 | 0.07 | 0.11 | 0.13 | 0.15 | 0.23 |

Below E = 0.70, no law exists: the compute plot then falls faster than the size plot. A lower E fits the size plot
better. But the law needs gamma < alpha. Gamma is the exponent of the compute curve, and alpha is the exponent of the
size curve. The GM-MASE law uses E = 0.738, with alpha / beta = 0.125 (the table of the laws). The GM-CRPS law uses
E = 0.517. Its fits that fit about as well have an alpha / beta of 0.011 to 0.055.

The next table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples.
The parameters come from the model code of cf, at window 8,192 and patch 16. The last 2 columns use alpha / beta = 1,
for a comparison.

| Width | Layers | Parameters | Samples, alpha / beta 0.125 | D2Z steps at batch 256 | Samples, alpha / beta 1 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 19.8M | 77k | 15M | 60k |
| 192 | 8+8 | 8.6M | 20.5M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 21.2M | 83k | 27M | 107k |
| 256 | 8+8 | 15.3M | 22.0M | 86k | 36M | 142k |
| 320 | 6+6 | 18.0M | 22.5M | 88k | 43M | 167k |
| 320 | 8+8 | 23.8M | 23.3M | 91k | 57M | 222k |
| 384 | 6+6 | 25.9M | 23.5M | 92k | 62M | 241k |
| 384 | 8+8 | 34.3M | 24.3M | 95k | 82M | 319k |
| 512 | 6+6 | 46.0M | 25.2M | 99k | 110M | 428k |
| 512 | 8+8 | 60.9M | 26.1M | 102k | 145M | 567k |

A run of 17.0M parameters trains since 2026-12-23 at 00:26 UTC. It has width 256, 9+9 layers, batch 64, the latent
sphere and L_rep 1. It uses muP from the 11.5M model. It has 130k D2Z steps, the choice of the user. It tests the
size term above 11.5M, and the gain from more samples than the compute-optimal 66k steps.

## The laws

| Loss | Score | Joint law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.738 + 0.0868 / N^0.434 + 0.473 / D^3.48 | size plot 3.6 %, compute plot 4.7 % |
| L_align | GM-CRPS | 0.517 + 0.0505 / N^0.473 + 25.2 / D^8.62 | size plot 2.9 %, compute plot 4.1 % |
| contrastive loss | GM-MASE | 0.766 + 0.033 / D^1.46, the law of the 11.5M column | 0.4 % |
| contrastive loss | GM-CRPS | 0.530 + 0.0213 / D^1.46, the law of the 11.5M column | 1.1 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.702 to 0.738 fits about as well. Its largest gap
is at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains
from more parameters and more samples.

The D term of the joint laws of L_align is uncertain. For GM-CRPS, beta is 7.9 to 37.5 among the fits that fit about
as well. Thus the D term is almost a step at 1M to 3M samples. For GM-MASE, the joint law is above 42 of the 153
L_align stops, at their N and D. Thus the law gives the compute-optimal line. It does not give the curve of one run
against its samples.

The contrastive runs have 3 sizes now: 0.37M, 1.45M and 11.5M. The 0.37M and 1.45M runs have their 80k stops only.
At each E, their compute
plot falls faster than their size plot, so no law of the 2 plots exists. The contrastive joint law is the law of the
11.5M column, the column with the most stops. The 10k to 60k stops of the 2 small runs come later.

The law of each plot, E + K / x^s, with its largest gap in parentheses. D is in millions. C is in units of 10^14 with
D = samples, and in units of 10^18 with D = float values.

| Loss | Score | Samples plot | Compute plot, D = samples | Compute plot, D = float values |
|---|---|---|---|---|
| L_align | GM-MASE | 0.746 + 0.0503 / D^0.467 (1.0 %) | 0.737 + 0.0513 / C^0.381 (4.7 %) | 0.748 + 0.067 / C^0.448 (2.6 %) |
| L_align | GM-CRPS | 0.531 + 0.0187 / D^1.45 (0.6 %) | 0.517 + 0.0244 / C^0.448 (4.1 %) | 0.521 + 0.0359 / C^0.506 (2.8 %) |
| contrastive loss | GM-MASE | 0.765 + 0.0369 / D^1.28 (0.1 %) | 0.740 + 0.0485 / C^0.62 (1.1 %) | 0.679 + 0.146 / C^0.287 (5.8 %) |
| contrastive loss | GM-CRPS | 0.530 + 0.023 / D^1.34 (0.1 %) | 0.518 + 0.0262 / C^0.672 (1.3 %) | 0.503 + 0.0675 / C^0.448 (3.8 %) |

These laws also use the largest E that fits about as well. For example, E of the GM-MASE law of L_align in the
compute plot, with D = samples, can be 0.703 to 0.737.

## Limits of the data

- The size columns differ in their settings. The best run of each of the 0.37M, 1.45M and 11.5M columns uses the
  latent sphere, batch 64 and window 32,768. The 6.5M and 8.6M columns have no run with the latent sphere. Their best
  runs use batch 256 and window 8,192. Thus the envelope mixes the model size with these settings.
- In the size plot, the largest gap of the joint law of L_align is at the 6.5M column (3.6 %). In the compute plot,
  it is at the 60k stop of the 1.45M run (4.7 %).
- The 46.0M runs (width 512, muP from the 11.5M settings) have their 10k stops only. They train now, and the 17.0M run
  too. The fits have no long run of more than 11.5M parameters yet.
- The 13 ablation runs of 11.5M have their 10k and 40k stops only. Their 80k stops come later.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps would test the D term of the 11.5M model. From
  5.1M to 27M samples, the joint law expects a gain of 0.002 in GM-MASE. This run waits for the OK of the user.

## The fits

- **Solid, the law of one plot.** Its form is E + K / x^s, and it fits one plot alone. The variable x is the samples
  or the compute. E, K and s are 0 or more: the score can only go down. The law stays at or below every
  stop of its loss. Its largest relative gap to the record stops is the smallest. A record stop (x) is the lowest
  stop of a bin of 0.2 decades. It must be lower than all the bins on its left. A law that can only go down cannot
  follow a higher bin. For each s, the fit is a linear program in E, K and the largest gap.
- **Solid in the size plot.** The line in log-log space of the score minus E, with E of the joint law of L_align. It
  stays at or below the lowest stop of each size column of L_align. Its largest weighted gap to these stops is the
  smallest. The weight of a column is the samples of its longest run over the most samples of all the columns.
- **Dashed, the joint law of L_align.** Along the compute-optimal line, the law has one curve in each plot, all with
  one plateau E. The size plot shows E + A' / N^alpha, the compute plot E + K / C^gamma, and the samples plot
  E + B' / D^beta. For each E, the size curve and the compute curve each stay at or below every point of their plot.
  Each has the smallest largest relative gap to the record stops of its plot. The fit takes the E whose larger gap of
  the 2 plots is the smallest, then the largest E within 0.2 points of it. Then beta = alpha gamma / (alpha - gamma),
  A = A' beta / (alpha + beta), and B comes from the compute-optimal model at one C.
- **Dashed, the joint law of the contrastive loss.** The same rule. When no E gives gamma < alpha, the law of the size
  column with the most stops: E + B / D^beta. It stays at or below every stop of the loss. Its largest gap to the record
  stops of the samples and compute plots is the smallest.
- **The runs of each fit.** Each loss: its runs, except the 18.0M column. The user decided it for L_align: «we didn't
  trained any proper good model of this size». The 7 L_align runs of 18.0M used a constant learning rate, or a D2Z
  second stage after 80k steps at a constant rate. The 16 contrastive runs of 18.0M use batch 256, windows of 1,024 to
  8,192 and no latent sphere. Each fit of a loss still stays at or below its 18.0M stops.
- **The scores of 29 runs come from their run folders.** The file details.json does not have these runs yet. The
  first update added 5 runs of 0.37M to 11.5M parameters. Then came 13 ablation runs of L_align at 11.5M parameters.
  Then came 9 contrastive runs of 0.37M to 11.5M parameters, and 2 L_align runs of 46.0M parameters. Their scores are
  the Timestral decode at the full window, on the 97 GIFT-Eval configurations.

## Files

- [`timestral_plots.html`](timestral_plots.html): the interactive page, with the training loss in its first tab.
- [`results/joint_laws.txt`](results/joint_laws.txt): the joint laws, the fits that fit about as well, and the law of
  each plot.
- [`results/plateau_profile.csv`](results/plateau_profile.csv): the largest gaps of the size and compute curves of
  L_align at each plateau E, with alpha, gamma, beta and a = gamma / alpha.
- [`results/training_length.csv`](results/training_length.csv): the samples for each model size.
- [`scripts/`](scripts): the code. It reads the run folders in `~/cf_runs/cf-513` on elisa, and writes into
  `~/cf_runs/timestral_curves`. `make_pages.py` makes the page. `plot_timestral_*.py` make the figures.
  `folder_runs.py` reads the scores of the runs that details.json does not have yet. `write_results.py <folder>`
  writes the results.
