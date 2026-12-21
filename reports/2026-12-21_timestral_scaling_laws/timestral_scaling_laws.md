# Scaling laws of the Timestral-backbone runs: train a bigger L_align model on more samples

One Chinchilla law for each loss links 3 plots of the head score of the 36 scored runs of #513: against the samples,
against the model size, and against the compute. For L_align, the law asks for samples that grow at least as fast as
the parameters. The contrastive runs gain almost nothing after 6.4M samples.

The interactive page [`timestral_plots.html`](timestral_plots.html) holds all the plots. Download it and open it in a
browser: it holds the data and Plotly. Hover a point to see the settings of its run. Hover a fit line to see its rule.

![GM-MASE and GM-CRPS against the compute C = 6 N D, with the line of each plot and the joint law of each loss](plots/score_vs_compute_loglog.png)

Dashed: the joint law of each loss, L(N, D) = E + A / N^alpha + B / D^beta, with N the parameters and D the samples.
It is the same law in the 3 plots. Solid: the line of this plot only. In the compute plot, the line of L_align falls
faster on GM-MASE (C^-0.061) than on GM-CRPS (C^-0.042). The line of the contrastive loss falls faster on GM-CRPS
(C^-0.037) than on GM-MASE (C^-0.020).

![GM-MASE and GM-CRPS against the samples, with the line of each plot and the joint law of each loss](plots/score_vs_samples_loglog.png)

The contrastive law touches the stops at 2.6M samples, then it becomes flat: after 6.4M samples, its D term is 0.002
or less. The L_align law shows its largest size, 11.6M, on the samples of the 11.6M runs.

![The score minus E against the model size](plots/score_vs_size_loglog.png)

The size plot shows the score minus E, the plateau of the law of L_align. This axis makes the gaps larger: a gap of
3 % of the score is approximately 30 % of the score minus E. The 11.6M runs saw at most 5.1M samples (batch 64), thus
the fits count their column with a weight of 0.2.

## Samples for a bigger model

At a fixed compute, the law of L_align gives the best samples D ~ N^(alpha / beta).

- GM-MASE fits about as well with each alpha / beta from 0.25 to 2: the largest gap is 2.9 % to 3.1 %.
- GM-CRPS fits best with alpha / beta from 1 to 2.5: the largest gap is 3.1 % to 3.25 %. At 0.25, the gap is 3.7 %.
- Thus the samples must grow at least as fast as the parameters: alpha / beta from 1 to 2.

The table starts from the D2Z runs at width 192 with 8+8 layers: 80k steps at batch 256, thus 20.5M samples. The
parameters come from the model code of cf, at window 8,192 and patch 16.

| Width | Layers | Parameters | Samples, alpha / beta 1 | D2Z steps at batch 256 | Samples, alpha / beta 2 | D2Z steps at batch 256 |
|---|---|---|---|---|---|---|
| 192 | 6+6 | 6.5M | 15M | 60k | 12M | 46k |
| 192 | 8+8 | 8.6M | 20M | 80k | 20M | 80k |
| 256 | 6+6 | 11.5M | 27M | 107k | 37M | 144k |
| 256 | 8+8 | 15.3M | 36M | 142k | 65M | 252k |
| 320 | 6+6 | 18.0M | 43M | 167k | 90M | 350k |
| 320 | 8+8 | 23.8M | 57M | 222k | 157M | 614k |
| 384 | 6+6 | 25.9M | 62M | 241k | 186M | 725k |
| 384 | 8+8 | 34.3M | 82M | 319k | 326M | 1.27M |
| 512 | 6+6 | 46.0M | 110M | 428k | 585M | 2.29M |
| 512 | 8+8 | 60.9M | 145M | 567k | 1,028M | 4.02M |

## The laws

| Loss | Score | Law, N and D in millions | Largest gap |
|---|---|---|---|
| L_align | GM-MASE | 0.724 + 1.72 / N^1.66 + 0.0573 / D^1.10 | 3.1 % |
| L_align | GM-CRPS | 0.525 + 7.55 / N^2.95 + 0.0145 / D^2.95 | 3.3 % |
| contrastive loss | GM-MASE | 0.787 + 0.513 / D^2.95 | 0.1 % |
| contrastive loss | GM-CRPS | 0.546 + 0.304 / D^2.95 | 0.2 % |

The data does not fix E. For the GM-MASE of L_align, each E from 0.02 to 0.72 fits about as well: the largest gap is
at most 0.2 points more. The laws use the largest such E. This law is the most careful: it gives the smallest gains
from more parameters and more samples.

## Limits of the data

- The fits have no model of more than 11.6M parameters. The 11.6M runs saw at most 5.1M samples, at batch 64. Thus
  the data does not fix E or alpha / beta.
- The 11.6M runs exist only at batch 64 and window 32,768. At 5.1M samples, the GM-MASE of the 6.5M runs is 0.850 at
  batch 64 and window 32,768, and 0.811 at batch 256 and window 8,192.
- A D2Z run at width 256 with 6+6 layers, batch 256 and 107k steps, would show if the 11.6M model gains after 5.1M
  samples. This run waits for the OK of the user.

## The fits

- **Solid, the line of one plot.** In log-log space, the line stays at or below every stop, and its slope is 0 or
  less. Its largest gap to the record stops is the smallest. A record stop (x) is the lowest stop of a bin of 0.2
  decades, when it is lower than all the bins on its left. A line that can only go down cannot follow a higher bin.
- **Dashed, the joint law of the loss.** The law stays at or below every stop. Its largest relative gap to the record
  stops of the 3 plots is the smallest. Each plot shows the lowest value of the law over the other variable. The
  samples plot shows it at the largest N, the size plot at the most samples, the compute plot on the line 6 N D = C.
- **The runs of each fit.** L_align: the runs of 6.5M to 11.6M parameters. The 7 L_align runs of 18.0M stay out.
  The user decided it: «we didn't trained any proper good model of this size». 5 of them used a constant learning
  rate. The other 2 are D2Z second stages after 80k steps at a constant rate. Contrastive loss: all its runs, which
  all have 18.0M parameters. Thus the contrastive law has no size term.
- **The weight of a size column.** The weight is the samples of the longest run of the column over the most samples
  of all the columns.

## Files

- [`timestral_plots.html`](timestral_plots.html): the interactive page, with the training loss in its first tab.
- [`results/joint_laws.txt`](results/joint_laws.txt): the laws, the fits that fit about as well, and the lines of
  the samples plot.
- [`results/training_length.csv`](results/training_length.csv): the samples for each model size.
- [`scripts/`](scripts): the code. It reads the run folders in `~/cf_runs/cf-513` on elisa, and writes into
  `~/cf_runs/timestral_curves`. `make_pages.py` makes the page. `plot_timestral_*.py` make the figures.
  `write_results.py <folder>` writes the results.
