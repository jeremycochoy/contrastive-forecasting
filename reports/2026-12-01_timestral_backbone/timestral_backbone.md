# Timestral backbone: the contrastive loss at window 4,096

The 20 / 0.025 / 0.25, tau 2.5 run matches our best Timestral-5M training on GM-MASE from 25k to 100k. At 60k and 80k, Timestral arm 3 is better than our 2 second stages, and the Timestral 8k run is better than our width-192 run from scratch, beyond the noise.

![](plots/scores_w4096.png)

## Window 1,024

![](plots/scores_by_term.png)

## Synthetic rows, window 8,192

![](plots/scores_synth_w8192.png)

![](plots/scores_synth_only_w8192.png)

## The D2Z runs of 80k steps

![](plots/scores_stage2_w8192.png)

## All L_align runs

![](plots/scores_l_align.png)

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
