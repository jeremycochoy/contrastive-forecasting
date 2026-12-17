# Timestral backbone

At 20k and 40k, our 8 + 8-layer run at patch 16 is inside the noise thresholds of each same-window Timestral run. From 60k, it is worse, beyond both thresholds of the Timestral run with convolution.

![](plots/gaps_w8192.png)

![](plots/scores_p32.png)

![](plots/scores_stage2_w8192.png)

![](plots/scores_l_align.png)

## Context 1,024

![](plots/scores_by_term.png)

## Window 4,096

![](plots/scores_w4096.png)

## Synthetic-only runs

![](plots/scores_synth_only_w8192.png)

## Loss parts

![](plots/loss_parts_w4096_weights.png)

![](plots/loss_parts.png)

## Positive pairs

![](plots/pull_cw1.png)

![](plots/tau_sweep_50k.png)

![](plots/loss_changes.png)

## Data

![](plots/data_check_w8192_p16.png)

![](plots/data_check_w32768_p32.png)

![](plots/data_check_w8192_d192h8.png)

![](plots/data_check.png)

[Details](details.json).
