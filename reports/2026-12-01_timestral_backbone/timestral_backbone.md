# Timestral backbone

At 80k, the Timestral run at window 8,192 is better than our width-192 L_align run, beyond the noise. Phase 2 of the width-192 run (window 32,768) ends worse than it starts, beyond the noise.

![](plots/scores_stage2_w8192.png)

![](plots/scores_l_align.png)

![](plots/scores_w4096.png)

## Window 1,024

![](plots/scores_by_term.png)

## Synthetic rows, window 8,192

![](plots/scores_synth_w8192.png)

![](plots/scores_synth_only_w8192.png)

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
