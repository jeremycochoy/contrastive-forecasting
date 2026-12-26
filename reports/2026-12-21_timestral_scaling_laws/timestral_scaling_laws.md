# Scaling laws of the Timestral-backbone runs: the L_align law gives a bigger model almost the same samples

Two fits of the form of Chinchilla describe the head score of the 73 scored runs of #513. The law of each plot, E + K /
x^s, fits one plot alone. The joint law of each loss has the form L(N, D) = E + A / N^alpha + B / D^beta. It fits 2
plots: the score against the model size N, and the score against the compute C = 6 N D. D is the samples. The samples
plot gives it no input. The user set this rule: the large models have few long runs.

For L_align, the joint law gives the compute-optimal samples D ~ N^0.01 for GM-MASE, and D ~ N^0.17 for GM-CRPS. Thus a
bigger model needs almost the same samples. The 2 runs of 46.0M parameters give the first test of the size term above
11.5M parameters. For GM-CRPS, they agree with the law: their best stop, 0.5280, is on the law. For GM-MASE, they gain
less than the law: their best stop is 0.7653, and the law gives 0.7408. The first run of 17.0M parameters has 9+9 layers
and 130k steps. It ends above the law in both scores: 0.7959 against 0.7595 in GM-MASE, and 0.5426 against 0.5299 in
GM-CRPS. A second run of 9+9 layers uses Depth-muP. At 130k, it scores 0.7744 in GM-MASE and 0.5353 in GM-CRPS: 2.0 %
and 1.0 % above the law. Its best GM-MASE stop is the 80k stop (0.7738). The D term of the GM-MASE law is almost a step,
so its compute-optimal samples are uncertain. The 10k stop of the 0.37M run with L_rep 1 sets the plateau E of this law.
With this stop, E is 0.655 and the law gives 0.7408 at 46.0M parameters. Without it, E is 0.734 and the law gives 0.7535
at 46.0M parameters. The contrastive runs have a joint law of the 2 plots too, but its largest gap is 8.4 %.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit to see its rule. The
scores were read on 2026-12-26 at 21:08 UTC.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the law of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Solid: the law of this plot. Its plateau comes from this plot only. Dashed: the joint law of each loss, at its lowest
value for each C. With D = samples, the GM-MASE joint law of L_align touches the 20k stop of the ablation run with no
SIGReg (0.7830). Its largest gap is 5.0 %, at the 60k stop of the 1.45M run. The GM-CRPS joint law of L_align touches
the same 20k stop (0.5387). It also touches the 80k stop of the 46.0M run with L_rep 1 (0.5280). At the lowest compute,
the record stop of L_align is the 10k stop of a 0.37M run. This run has L_rep 1 and the latent sphere. It scores 0.9989
in GM-MASE, and the 0.37M run with no L_rep scores 1.0282 at the same stop. In GM-MASE, this run is also ahead at 20k
(0.9344 against 0.9436), but behind at 40k (0.9042 against 0.8899). At 80k, it scores 0.8896 against 0.8909, the lowest
GM-MASE stop of the 0.37M runs. Each fit stays at or below every stop of its loss. The pale runs are the 18.0M runs of
each loss. They use old settings, and no fit targets them.

![GM-MASE and GM-CRPS against the samples, with the law of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

On GM-MASE, the law of this plot stays within 1.0 % of the record stops of L_align. On GM-CRPS, it stays within 1.1 %.
The ablation run with no SIGReg has the lowest L_align stops at 10k (0.8076) and at 20k (0.7830). The 46.0M run with
no L_rep has the lowest stop at 80k (0.7653). The dashed L_align curve is the joint law along the compute-optimal
line: at each C, the model size with the lowest law. This plot gives the joint law no input. Stops below this curve
come from larger models with the same samples, which used more compute.

![GM-MASE and GM-CRPS against the model size](plots/score_vs_size_loglog.png)

Each y axis of the score plots shows the score, with the spacing of log(score - E). E of a panel is the lowest plateau
of its laws. Thus each law is a straight line or bends toward less gain. In the size plot, E is the plateau of the
contrastive joint law: 0.630 for GM-MASE and 0.477 for GM-CRPS. The solid line is the fit of this plot, with the plateau
of the L_align joint law (0.655 and 0.526). The dashed L_align joint law lies on it. Each doubling of the model lowers
the score minus this plateau on the line: by 13 % for GM-MASE, and by 39 % for GM-CRPS. For GM-MASE, the lowest stop of
the 11.5M column is 0.7695, the 80k stop of the ablation run with no SIGReg. A size column counts with a weight: the
samples of its longest run over the most samples. The runs of 0.37M, 1.45M and 11.5M saw at most 5.1M samples, at batch
64: their weight is 0.2. The 46.0M column has the same weight. The weight of 6.5M is 1, the weight of 8.6M is 0.8, and
the weight of 17.0M is 0.33.

![The training loss of each run against the samples, colored by the best GM-MASE of the run](plots/train_loss_loglog.png)

The training loss of the 26 contrastive runs and of the 47 L_align runs. The color gives the best GM-MASE of the run,
and a diamond marks the stop with that score. Black labels name the lowest curves of the runs with a best GM-MASE of
0.84 or less. In each panel, they name the lowest curves at the end. In the L_align panel, they also name the 3 lowest
early dips and the 2 runs of 9 + 9 layers. The curves of these 2 runs end at the same point, so each of their labels
points at the best stop of its run.

## Samples for a bigger model

At a fixed compute, the joint law of L_align gives the best samples D ~ N^(alpha / beta). One law has one plateau E
for both plots, and E sets alpha / beta. This table gives the largest gap of each plot at each E, for GM-MASE.

| E | 0.60 | 0.62 | 0.64 | 0.65 | 0.66 to 0.715 | 0.72 | 0.735 | 0.745 | 0.755 |
|---|---|---|---|---|---|---|---|---|---|
| Size plot | 3.1 % | 3.2 % | 3.2 % | 3.3 % | no law | 3.7 % | 3.9 % | 4.1 % | 4.3 % |
| Compute plot | 5.9 % | 5.5 % | 5.2 % | 5.1 % | no law | 5.3 % | 5.6 % | 5.9 % | 6.2 % |
| alpha / beta | 0.03 | 0.03 | 0.03 | 0.01 | no law | 0.01 | 0.05 | 0.12 | 0.24 |

A lower E fits the size plot better. But the law needs gamma < alpha. Gamma is the exponent of the compute curve, and
alpha is the exponent of the size curve. From E = 0.66 to E = 0.715, no law exists: for these E, the compute curve falls
faster than the size curve. Without the 10k stop of the 0.37M run with L_rep 1, no law exists below E = 0.719 for
GM-MASE. The law then uses E = 0.734, with alpha / beta = 0.044 and a largest gap of 5.5 %. With this stop, it uses E =
0.655, with alpha / beta = 0.011 and a largest gap of 5.0 % (the table of the laws). The best law above E = 0.715 has a
largest gap of 5.3 %. The GM-CRPS law uses E = 0.526, with alpha / beta = 0.174.

The next table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples. The
parameters come from the model code of cf, at window 8,192 and patch 16. The last 2 columns use alpha / beta = 1, for
a comparison.

| Width | Layers | Parameters | Samples, alpha / beta 0.011 | D2Z steps at batch 256 | Samples, alpha / beta 1 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 20.4M | 80k | 15M | 60k |
| 192 | 8+8 | 8.6M | 20.5M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 20.5M | 80k | 27M | 107k |
| 256 | 8+8 | 15.3M | 20.6M | 80k | 36M | 142k |
| 320 | 6+6 | 18.0M | 20.6M | 81k | 43M | 167k |
| 320 | 8+8 | 23.8M | 20.7M | 81k | 57M | 222k |
| 384 | 6+6 | 25.9M | 20.7M | 81k | 62M | 241k |
| 384 | 8+8 | 34.3M | 20.8M | 81k | 82M | 319k |
| 512 | 6+6 | 46.0M | 20.9M | 81k | 110M | 428k |
| 512 | 8+8 | 60.9M | 20.9M | 82k | 145M | 567k |

A run of 17.0M parameters started on 2026-12-23 at 00:26 UTC. It has width 256, 9+9 layers, batch 64, the latent sphere
and L_rep 1. It uses muP from the 11.5M model: the width rules, and each residual branch times 6/9. Its learning rate
has no depth factor. It has 130k D2Z steps, the choice of the user. The trainer stopped at its 80k save because the
credit did not cover the rest. It continued from that save at 14:03 UTC, after the user added credit.

At 130k, the run scores 0.7959 in GM-MASE and 0.5426 in GM-CRPS. For this run, the joint law of L_align gives 0.7595 and
0.5299. Thus the run ends 4.8 % above the law in GM-MASE, and 2.4 % above it in GM-CRPS.

| Stop | Score | 17.0M, 9+9 layers, 130k steps | 17.0M, Depth-muP | 11.5M, 6+6 layers, 80k steps, seed 1 | 11.5M, seed 2 |
|---|---|---|---|---|---|
| 10k | GM-MASE | 0.8355 | 0.8370 | 0.8531 | 0.8597 |
| 20k | GM-MASE | 0.8061 | 0.7976 | 0.7982 | 0.8142 |
| 40k | GM-MASE | 0.8030 | 0.7863 | 0.7877 | 0.8037 |
| 80k | GM-MASE | 0.7985 | 0.7738 | 0.7717 | 0.7956 |
| 130k | GM-MASE | 0.7959 | 0.7744 | - | - |
| 10k | GM-CRPS | 0.5660 | 0.5746 | 0.5836 | 0.5797 |
| 20k | GM-CRPS | 0.5482 | 0.5428 | 0.5511 | 0.5530 |
| 40k | GM-CRPS | 0.5536 | 0.5429 | 0.5478 | 0.5617 |
| 80k | GM-CRPS | 0.5452 | 0.5442 | 0.5336 | 0.5509 |
| 130k | GM-CRPS | 0.5426 | 0.5353 | - | - |

The 2 runs of 11.5M differ only in the seed. The first 17.0M run has seed 1 and 4 differences from them. The 11.5M runs
have 6+6 layers, 80k steps and no muP, and they read a local copy of the data. The first 17.0M run streams its data from
the Hugging Face Hub. At 80k, the 2 seeds of 11.5M differ by 0.024 in GM-MASE and by 0.017 in GM-CRPS. Compare the ends
of the runs: the first 17.0M run at 130k, the 11.5M runs at 80k. This 17.0M run is between the 2 seeds in GM-CRPS, and
0.0003 above seed 2 in GM-MASE. The 2 runs of 46.0M score better than this 17.0M run: 0.7653 and 0.7661 in GM-MASE at
80k.

A second run of 9+9 layers started on 2026-12-24 at 23:11 UTC. It has the same flags and a new code version. In this
code, muP has the depth rule of Depth-muP. This rule multiplies each residual branch and the learning rate of its weight
matrices by sqrt(6/9) = 0.82. It also streams its data from the Hugging Face Hub. At 10k, it scores 0.0015 and 0.0086
above the first run. From 20k on, it scores below the first run at each stop. At 80k, it scores 0.7738 in GM-MASE and
0.5442 in GM-CRPS: 0.0247 and 0.0010 below the first run. This is the best GM-MASE stop of 17.0M, 0.0221 below the 130k
stop of the first run. In GM-CRPS, the run does not gain from 20k to 80k (0.5428, 0.5429 and 0.5442). At 130k, it scores
0.7744 in GM-MASE and 0.5353 in GM-CRPS: 0.0215 and 0.0073 below the first run. Thus its GM-MASE does not gain after 80k
(0.7738 and 0.7744). Its GM-CRPS gains 0.0089 from the 80k stop to the end. At 130k, the joint law gives 0.7595 and
0.5299, so the run ends 2.0 % and 1.0 % above the law. Its 130k stop is between the 2 seeds of 11.5M at 80k, near seed 1
(0.0027 and 0.0017 above it). From 10k to 80k, the 2 seeds of 11.5M differ by up to 0.024 in GM-MASE and 0.017 in
GM-CRPS.

## The runs of 46.0M parameters

The 2 runs of 46.0M parameters have width 512 and 6+6 layers. They use muP from the 11.5M settings, and 80k D2Z steps
at batch 64. Each has a run of 11.5M with the same settings. The law at 46.0M is its value along the compute-optimal
line.

| Run | Score | 11.5M, 80k | 46.0M, 80k | Joint law at 46.0M |
|---|---|---|---|---|
| no L_rep | GM-MASE | 0.7773 | 0.7653 | 0.7408 |
| L_rep 1 | GM-MASE | 0.7717 | 0.7661 | 0.7408 |
| no L_rep | GM-CRPS | 0.5364 | 0.5300 | 0.5280 |
| L_rep 1 | GM-CRPS | 0.5336 | 0.5280 | 0.5280 |

For GM-CRPS, the runs agree with the law. For GM-MASE, they gain less than the law. From 11.5M to 46.0M, their gain in
the score minus E gives a size exponent of 0.04 to 0.07. The law has 0.21. The 46.0M column has a weight of 0.2, so the
law stays 3.2 % below its best GM-MASE stop.

## The laws

| Loss | Score | Joint law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.655 + 0.189 / N^0.208 + 5,020 / D^19.4 | size plot 3.3 %, compute plot 5.0 % |
| L_align | GM-CRPS | 0.526 + 0.032 / N^0.71 + 0.281 / D^4.08 | size plot 3.5 %, compute plot 5.3 % |
| contrastive loss | GM-MASE | 0.630 + 0.232 / N^0.217 + 1.78 / D^6.66 | size plot 4.9 %, compute plot 8.4 % |
| contrastive loss | GM-CRPS | 0.477 + 0.111 / N^0.292 + 14.9 / D^8.98 | size plot 4.4 %, compute plot 7.5 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.639 to 0.655 fits about as well. Its largest gap is
at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains from
more parameters and more samples.

The D term of the joint laws is uncertain. Among the fits that fit about as well, beta is 8.7 to 19 for the GM-MASE of
L_align. For its GM-CRPS, beta is 4.1 to 27. Thus the D term is almost a step at 1M to 3M samples. For GM-MASE, the
joint law is above 66 of the 210 L_align stops, at their N and D. Thus the law gives the compute-optimal line. It does
not give the curve of one run against its samples.

The contrastive runs have 3 sizes: 0.37M, 1.45M and 11.5M parameters. Each size has a run with all 5 stops, from 10k
to 80k steps. Their joint law has a = 0.97: the compute curve falls almost as fast as the size curve. Thus its D term
is almost a step too. Its largest gap is 8.4 % on the compute plot, at the 60k stop of the 1.45M run.

The law of each plot, E + K / x^s, with its largest gap in parentheses. D is in millions. C is in units of 10^14 with
D = samples, and in units of 10^18 with D = float values.

| Loss | Score | Samples plot | Compute plot, D = samples | Compute plot, D = float values |
|---|---|---|---|---|
| L_align | GM-MASE | 0.764 + 0.0204 / D^1.7 (1.0 %) | 0.699 + 0.0809 / C^0.299 (5.0 %) | 0.727 + 0.0838 / C^0.381 (2.9 %) |
| L_align | GM-CRPS | 0.527 + 0.0152 / D^2.09 (1.1 %) | 0.493 + 0.0443 / C^0.324 (4.2 %) | 0.509 + 0.0464 / C^0.43 (3.1 %) |
| contrastive loss | GM-MASE | 0.766 + 0.0344 / D^1.39 (0.2 %) | 0.236 + 0.55 / C^0.0819 (7.3 %) | 0.624 + 0.202 / C^0.216 (7.7 %) |
| contrastive loss | GM-CRPS | 0.530 + 0.023 / D^1.34 (0.1 %) | 0.161 + 0.382 / C^0.0819 (5.9 %) | 0.387 + 0.183 / C^0.177 (5.8 %) |

These laws also use the largest E that fits about as well. For example, E of the GM-MASE law of L_align in the compute
plot, with D = samples, can be 0.655 to 0.699.

## Limits of the data

- The size columns differ in their settings. The best run of each of the 0.37M, 1.45M and 11.5M columns uses the
  latent sphere, batch 64 and window 32,768. The 6.5M and 8.6M columns have no run with the latent sphere. Their best
  runs use batch 256 and window 8,192. Thus the envelope mixes the model size with these settings.
- The ablation run with no SIGReg has the best GM-MASE stops of L_align at 11.5M. They are 0.8076 at 10k, 0.7830 at
  20k, 0.7781 at 40k and 0.7695 at 80k steps. Thus the envelope of 11.5M also mixes in this setting.
- In the size plot, the largest gap of the joint law of L_align is at the 6.5M column (3.3 %). In the compute plot, it
  is at the 60k stop of the 1.45M run (5.0 %).
- The 2 runs of 46.0M have their 10k, 20k, 40k and 80k stops. The 2 runs of 17.0M have their 10k, 20k, 40k, 80k and 130k
  stops. Above 11.5M, no run has a 60k stop. The 0.37M run with L_rep 1 has its 10k, 20k, 40k and 80k stops. The 1.45M
  run with 4 heads and muP from width 64 has the same stops. At 80k, it scores 0.8637 in GM-MASE and 0.5916 in GM-CRPS.
  The 1.45M run with 8 heads and no muP scores 0.8443 and 0.5784 at this stop.
- The contrastive run of 11.5M with tau 2.5 and the latent sphere has 3 seeds. Seed 1 reads a local copy of the
  data. Seeds 2 and 3 stream it from the Hugging Face Hub. At 10k, 20k, 40k and 80k, seed 1 has the lowest GM-MASE
  and the lowest GM-CRPS. At 80k, the 3 seeds score 0.7728, 0.8164 and 0.7832 in GM-MASE. In GM-CRPS, they score
  0.5368, 0.5691 and 0.5559. The 2 seeds of the 11.5M L_align run both read the local copy. At 80k, they differ by
  0.024 in GM-MASE.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps would test the D term of the 11.5M model. From
  5.1M to 27M samples, the joint law expects a gain of less than 0.001 in GM-MASE. The reason: its D term is almost
  a step. This run waits for the OK of the user.

## The fits

- **Solid, the law of one plot.** Its form is E + K / x^s, and it fits one plot alone. The variable x is the samples
  or the compute. E, K and s are 0 or more: the score can only go down. The law stays at or below every
  stop of its loss. Its largest relative gap to the record stops is the smallest. A record stop (x) is the lowest
  stop of a bin of 0.2 decades. It must be lower than all the bins on its left. A law that can only go down cannot
  follow a higher bin. For each s, the fit is a linear program in E, K and the largest gap.
- **The y axis of the score plots.** It shows the score, with the spacing of log(score - E). E of a panel is the
  lowest plateau of its laws. A law with this plateau is a straight line. A law with a higher plateau bends toward
  less gain. No law bends down.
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
- **The runs of #528.** The 8 runs of #528 are L_align runs of 0.37M parameters with SIGReg in place of the EMA teacher.
  They stay out of the plots and the fits. Their best stop is 1.44 in GM-MASE. The best stop of the 0.37M runs in the
  plots is 0.8896 in GM-MASE.
- **The scores of 37 runs come from their run folders.** The file details.json does not have these runs yet. They are 11
  contrastive runs and 26 L_align runs. The contrastive runs have 0.37M to 11.5M parameters. Of the L_align runs, 15 are
  ablation runs at 11.5M parameters. The other 11 have 0.37M to 46.0M parameters, with 2 runs each of 0.37M, 1.45M,
  17.0M and 46.0M parameters. Their scores are the Timestral decode at the full window, on the 97 GIFT-Eval
  configurations.

## Files

- [`timestral_plots.html`](timestral_plots.html): the interactive page, with the training loss in its first tab.
- [`results/joint_laws.txt`](results/joint_laws.txt): the joint laws, the fits that fit about as well, and the law of
  each plot.
- [`results/plateau_profile.csv`](results/plateau_profile.csv): the largest gaps of the size and compute curves of
  L_align at each plateau E, with alpha, gamma, beta and a = gamma / alpha.
- [`results/training_length.csv`](results/training_length.csv): the samples for each model size.
- [`scripts/`](scripts): the code. It reads the run folders in `~/cf_runs/cf-513` on elisa, and writes into
  `~/cf_runs/timestral_curves`. `make_pages.py` makes the page. `plot_timestral_*.py` make the figures.
  `shifted_axis.py` makes the y axes of the score plots.
  `folder_runs.py` reads the scores of the runs that details.json does not have yet. `write_results.py <folder>`
  writes the results. A code version that `~/cf_runs/cf-513` does not have comes from the cf clone, into
  `~/cf_runs/timestral_curves/code_cache`.
