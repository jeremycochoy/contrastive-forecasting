# Scaling laws of the Timestral-backbone runs: the L_align law gives a bigger model almost the same samples

Two fits of the form of Chinchilla describe the head score of the 68 scored runs of #513. The law of each plot,
E + K / x^s, fits one plot alone. The joint law of each loss has the form L(N, D) = E + A / N^alpha + B / D^beta. It
fits 2 plots: the score against the model size N, and the score against the compute C = 6 N D. D is the samples. The
samples plot gives it no input, because no large model has a long run yet. The user set this rule.

For L_align, the joint law gives the compute-optimal samples D ~ N^0.04 for GM-MASE, and D ~ N^0.08 for GM-CRPS. Thus
a bigger model needs almost the same samples. For GM-MASE, a model of 17.0M parameters (width 256, 9+9 layers) is
compute-optimal at 48k steps of batch 64. The 11.5M model is compute-optimal at 47k steps. These numbers are
uncertain: the D term of the law is almost a step. The contrastive runs now have a joint law of the 2 plots too, but
its largest gap is 8.4 %.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit to see its rule.
The scores were read on 2026-12-23 at 07:11 UTC.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the law of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Solid: the law of this plot. Its plateau comes from this plot only. Dashed: the joint law of each loss, at its lowest
value for each C. With D = samples, the GM-MASE joint law of L_align comes within 0.2 % of 3 stops. They are the 20k
stop of the ablation run with no SIGReg (0.7830), and the 20k and 40k stops of the 0.37M run. Its largest gap is
5.6 %, at the 60k stop of the 1.45M run. Each fit stays at or below every stop of its loss. The pale runs are the
18.0M runs of each loss. They use old settings, and no fit targets them.

![GM-MASE and GM-CRPS against the samples, with the law of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

On GM-MASE, the law of this plot stays within 0.6 % of the record stops of L_align. On GM-CRPS, it stays within
0.4 %. The ablation run with no SIGReg has the lowest L_align stops at 10k (0.8076) and at 20k (0.7830). The dashed
L_align curve is the joint law along the compute-optimal line: at each C, the model size with the lowest law. This
plot gives the joint law no input. Stops below this curve come from larger models with the same samples, which used
more compute.

![The score minus E against the model size](plots/score_vs_size_loglog.png)

The size plot shows the score minus E, the plateau of the joint law of L_align. On this axis, the law E + A' / N^alpha
is a straight line. The solid line is the fit of this plot with the same E. The dashed joint law lies on it. Each
doubling of the model lowers the score minus E on the line: by 28 % for GM-MASE, and by 38 % for GM-CRPS. For GM-MASE,
the lowest stop of the 11.5M column is 0.7695, the 80k stop of the ablation run with no SIGReg. A size column counts
with a weight: the samples of its longest run over the most samples. The runs of 0.37M, 1.45M and 11.5M saw at most
5.1M samples, at batch 64: their weight is 0.2. The weight of 6.5M is 1, and the weight of 8.6M is 0.8. The 46.0M runs
have their 10k stops only: their weight is 0.025.

![The training loss of each run against the samples, colored by the best GM-MASE of the run](plots/train_loss_loglog.png)

The training loss of the 25 contrastive runs and of the 43 L_align runs. The color gives the best GM-MASE of the run,
and a diamond marks the stop with that score.

## Samples for a bigger model

At a fixed compute, the joint law of L_align gives the best samples D ~ N^(alpha / beta). One law has one plateau E
for both plots, and E sets alpha / beta. This table gives the largest gap of each plot at each E, for GM-MASE.

| E | 0.735 | 0.74 | 0.745 | 0.75 | 0.755 | 0.76 |
|---|---|---|---|---|---|---|
| Size plot | 3.9 % | 4.0 % | 4.1 % | 4.2 % | 4.3 % | 4.5 % |
| Compute plot | 5.5 % | 5.6 % | 5.7 % | 5.9 % | 6.1 % | 6.4 % |
| alpha / beta | 0.02 | 0.04 | 0.08 | 0.11 | 0.17 | 0.25 |

Below E = 0.73, no law exists: the compute plot then falls faster than the size plot. A lower E fits the size plot
better. But the law needs gamma < alpha. Gamma is the exponent of the compute curve, and alpha is the exponent of the
size curve. The GM-MASE law uses E = 0.741, with alpha / beta = 0.044 (the table of the laws). The GM-CRPS law uses
E = 0.527, with alpha / beta = 0.078.

The next table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples.
The parameters come from the model code of cf, at window 8,192 and patch 16. The last 2 columns use alpha / beta = 1,
for a comparison.

| Width | Layers | Parameters | Samples, alpha / beta 0.044 | D2Z steps at batch 256 | Samples, alpha / beta 1 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 20.2M | 79k | 15M | 60k |
| 192 | 8+8 | 8.6M | 20.5M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 20.7M | 81k | 27M | 107k |
| 256 | 8+8 | 15.3M | 21.0M | 82k | 36M | 142k |
| 320 | 6+6 | 18.0M | 21.2M | 83k | 43M | 167k |
| 320 | 8+8 | 23.8M | 21.4M | 84k | 57M | 222k |
| 384 | 6+6 | 25.9M | 21.5M | 84k | 62M | 241k |
| 384 | 8+8 | 34.3M | 21.8M | 85k | 82M | 319k |
| 512 | 6+6 | 46.0M | 22.0M | 86k | 110M | 428k |
| 512 | 8+8 | 60.9M | 22.3M | 87k | 145M | 567k |

A run of 17.0M parameters trains since 2026-12-23 at 00:26 UTC. It has width 256, 9+9 layers, batch 64, the latent
sphere and L_rep 1. It uses muP from the 11.5M model. It has 130k D2Z steps, the choice of the user. It tests the
size term above 11.5M, and the gain from more samples than the compute-optimal 48k steps.

## The laws

| Loss | Score | Joint law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.741 + 0.0873 / N^0.478 + 198 / D^11 | size plot 4.0 %, compute plot 5.6 % |
| L_align | GM-CRPS | 0.527 + 0.0344 / N^0.702 + 11.9 / D^9.04 | size plot 3.3 %, compute plot 5.4 % |
| contrastive loss | GM-MASE | 0.630 + 0.232 / N^0.217 + 1.78 / D^6.66 | size plot 4.9 %, compute plot 8.4 % |
| contrastive loss | GM-CRPS | 0.477 + 0.111 / N^0.292 + 14.9 / D^8.98 | size plot 4.4 %, compute plot 7.5 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.731 to 0.741 fits about as well. Its largest gap
is at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains
from more parameters and more samples.

The D term of the joint laws is uncertain. Among the fits that fit about as well, beta is 8.6 to 39 for the GM-MASE of
L_align. For its GM-CRPS, beta is 8.9 to 58. Thus the D term is almost a step at 1M to 3M samples. For GM-MASE, the
joint law is above 55 of the 182 L_align stops, at their N and D. Thus the law gives the compute-optimal line. It does
not give the curve of one run against its samples.

The contrastive runs have 3 sizes: 0.37M, 1.45M and 11.5M parameters. Each size has a run with all 5 stops, from 10k
to 80k steps.
Their joint law has a = 0.97: the compute curve falls almost as fast as the size curve. Thus its D term is almost a
step too. Its largest gap is 8.4 % on the compute plot, at the 60k stop of the 1.45M run.

The law of each plot, E + K / x^s, with its largest gap in parentheses. D is in millions. C is in units of 10^14 with
D = samples, and in units of 10^18 with D = float values.

| Loss | Score | Samples plot | Compute plot, D = samples | Compute plot, D = float values |
|---|---|---|---|---|
| L_align | GM-MASE | 0.769 + 0.0158 / D^2 (0.6 %) | 0.699 + 0.0809 / C^0.299 (5.0 %) | 0.736 + 0.0748 / C^0.43 (2.8 %) |
| L_align | GM-CRPS | 0.534 + 0.00678 / D^3.54 (0.4 %) | 0.509 + 0.0278 / C^0.43 (4.5 %) | 0.517 + 0.0376 / C^0.506 (3.3 %) |
| contrastive loss | GM-MASE | 0.766 + 0.0344 / D^1.39 (0.2 %) | 0.236 + 0.55 / C^0.0819 (7.3 %) | 0.624 + 0.202 / C^0.216 (7.7 %) |
| contrastive loss | GM-CRPS | 0.530 + 0.023 / D^1.34 (0.1 %) | 0.161 + 0.382 / C^0.0819 (5.9 %) | 0.387 + 0.183 / C^0.177 (5.8 %) |

These laws also use the largest E that fits about as well. For example, E of the GM-MASE law of L_align in the
compute plot, with D = samples, can be 0.652 to 0.699.

## Limits of the data

- The size columns differ in their settings. The best run of each of the 0.37M, 1.45M and 11.5M columns uses the
  latent sphere, batch 64 and window 32,768. The 6.5M and 8.6M columns have no run with the latent sphere. Their best
  runs use batch 256 and window 8,192. Thus the envelope mixes the model size with these settings.
- The ablation run with no SIGReg has the best GM-MASE stops of L_align at 11.5M. They are 0.8076 at 10k, 0.7830 at
  20k, 0.7781 at 40k and 0.7695 at 80k steps. Thus the envelope of 11.5M also mixes in this setting.
- In the size plot, the largest gap of the joint law of L_align is at the 6.5M column (4.0 %). In the compute plot,
  it is at the 60k stop of the 1.45M run (5.6 %).
- The 46.0M runs (width 512, muP from the 11.5M settings) have their 10k stops only. They train now, and the 17.0M run
  too. The fits have no long run of more than 11.5M parameters yet.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps would test the D term of the 11.5M model. From
  5.1M to 27M samples, the joint law expects a gain of less than 0.001 in GM-MASE. The reason: its D term is almost
  a step. This run waits for the OK of the user.

## The fits

- **Solid, the law of one plot.** Its form is E + K / x^s, and it fits one plot alone. The variable x is the samples
  or the compute. E, K and s are 0 or more: the score can only go down. The law stays at or below every
  stop of its loss. Its largest relative gap to the record stops is the smallest. A record stop (x) is the lowest
  stop of a bin of 0.2 decades. It must be lower than all the bins on its left. A law that can only go down cannot
  follow a higher bin. For each s, the fit is a linear program in E, K and the largest gap.
- **Solid in the size plot.** The line in log-log space of the score minus E, with E of the joint law of L_align. It
  stays at or below the lowest stop of each size column of L_align. Its largest weighted gap to these stops is the
  smallest. The weight of a column is the samples of its longest run over the most samples of all the columns.
- **Dashed, the joint law of a loss.** Along the compute-optimal line, the law has one curve in each plot, all with
  one plateau E. The size plot shows E + A' / N^alpha, the compute plot E + K / C^gamma, and the samples plot
  E + B' / D^beta. For each E, the size curve and the compute curve each stay at or below every point of their plot.
  Each has the smallest largest relative gap to the record stops of its plot. The fit takes the E whose larger gap of
  the 2 plots is the smallest, then the largest E within 0.2 points of it. Then beta = alpha gamma / (alpha - gamma),
  A = A' beta / (alpha + beta), and B comes from the compute-optimal model at one C.
- **When no E gives gamma < alpha.** Then the joint law is the law of the size column with the most stops:
  E + B / D^beta. It stays at or below every stop of the loss. Its largest gap to the record stops of the samples and
  compute plots is the smallest.
- **The runs of each fit.** Each loss: its runs, except the 18.0M column. The user decided it for L_align: «we didn't
  trained any proper good model of this size». The 7 L_align runs of 18.0M used a constant learning rate, or a D2Z
  second stage after 80k steps at a constant rate. The 16 contrastive runs of 18.0M use batch 256, windows of 1,024 to
  8,192 and no latent sphere. Each fit of a loss still stays at or below its 18.0M stops.
- **The scores of 32 runs come from their run folders.** The file details.json does not have these runs yet. The
  first update added 5 runs of 0.37M to 11.5M parameters. Then came 15 ablation runs of L_align at 11.5M parameters.
  Then came 10 contrastive runs of 0.37M to 11.5M parameters, and 2 L_align runs of 46.0M parameters. Their scores are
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
  writes the results. A code version that `~/cf_runs/cf-513` does not have comes from the cf clone, into
  `~/cf_runs/timestral_curves/code_cache`.
