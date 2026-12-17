# Timestral backbone

At the last step, each of our width-192 EMA-ramp runs is worse than the same-window Timestral run with convolution. On GM-MASE and GM-CRPS, each gap is beyond its noise threshold.

![](plots/gaps_conv3.png)

![](plots/scores_p32.png)

## Against Timestral with no convolution

![](plots/gaps_noconv.png)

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
