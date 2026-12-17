# Timestral backbone

At the Timestral width, our L_align runs score worse than the Timestral run at the same window, on both metrics at every stop. At the last stop, each GM-CRPS gap exceeds the noise threshold.

![](plots/scores_stage2_w8192.png)

![](plots/scores_l_align.png)

## Patch 32

![](plots/scores_p32.png)

## Context 1,024

![](plots/scores_by_term.png)

## Window 4,096

![](plots/scores_w4096.png)

## Loss parts

![](plots/loss_parts_w4096_weights.png)

![](plots/loss_parts.png)

## Positive pairs

![](plots/pull_cw1.png)

![](plots/tau_sweep_50k.png)

![](plots/loss_changes.png)

## Synthetic-only runs

![](plots/scores_synth_only_w8192.png)

## Data

![](plots/data_check_w8192_d192h8.png)

![](plots/data_check.png)

[Details](details.json).
