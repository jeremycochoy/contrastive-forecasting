# Timestral backbone: the contrastive loss at window 4,096

The 20 / 0.025 / 0.25, tau 2.5 run matches our best Timestral-5M training on GM-MASE from 25k to 100k. It diverges at 125k. Our second stages stay flat from 10k to 80k. The Timestral arm 3 keeps falling, and at 60k and 80k it is better than both beyond the noise.

![](plots/scores_w4096.png)

## Window 1,024

![](plots/scores_by_term.png)

## Synthetic rows, window 8,192

![](plots/scores_synth_w8192.png)

![](plots/scores_synth_only_w8192.png)

## Second stage, window 8,192

![](plots/scores_stage2_w8192.png)

## Loss parts

![](plots/loss_parts_w4096_weights.png)

![](plots/loss_parts.png)

## Positive pairs

![](plots/pull_cw1.png)

![](plots/tau_sweep_50k.png)

![](plots/loss_changes.png)

## Data

![](plots/data_check.png)

Details: [details.json](details.json).
