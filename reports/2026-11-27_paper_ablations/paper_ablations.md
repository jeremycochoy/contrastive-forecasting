# Ablations of the reference recipe: five of the 15 finished changes worse by more than the noise of one training

![The GM-MASE of each ablation at 166k steps against the reference](plots/ablation_gm_mase_166k.png)

![The GM-MASE of each ablation at each stop, with the two reference trainings](plots/ablation_gm_mase_steps.png)

Five changes are worse than the reference in GM-MASE by more than the noise of one training at each stop from 50k to 166k (instance normalization, no convolution, no dropout, no SIGReg on h, L_align at distance 1).

![The GM-CRPS of each ablation at 166k steps against the reference](plots/ablation_gm_crps_166k.png)

![The GM-CRPS of each ablation at each stop, with the two reference trainings](plots/ablation_gm_crps_steps.png)

In GM-CRPS, four of these five changes are worse, and "no SIGReg on h" shows no clear difference.

![The reference, its second training and its cooldowns, and the size of the GM-MASE gaps between two scores of the same recipe](plots/noise_of_one_training.png)

The reference training resumed 4 times and, from 35k to 45k steps, read a stream module that the ablation trainings did not use.

![The same curves and gaps in GM-CRPS](plots/noise_of_one_training_crps.png)

![The parts of the training loss of each run](plots/loss_composition.png)

![The total and the SIGReg parts of the training loss, log scale](plots/loss_small_terms.png)

![The GM-MASE and the GM-CRPS of our two 6+6-layer models and the Moirai copy](plots/gm_curves_6p6.png)

| Change | GM-MASE, 166k | Gap to the reference | Mean gap from 50k on | Stops above the reference | GM-MASE verdict (noise of one training: 0.0065) | GM-CRPS, 166k | Gap to the reference | GM-CRPS verdict (noise of one training: 0.0111) |
|---|---|---|---|---|---|---|---|---|
| No synthetic series | 0.9301 | -0.0002 | -0.0012 | 4 of 8 | no clear difference | 0.6655 | +0.0060 | no clear difference |
| No crossfade series | 0.9285 | -0.0018 | +0.0009 | 4 of 8 | no clear difference | 0.6611 | +0.0016 | no clear difference |
| No mixup | 0.9366 | +0.0063 | +0.0057 | 6 of 8 | no clear difference | 0.6595 | +0.0000 | no clear difference |
| Instance norm. (also: other loss anchors, head on the uni2ts split) | 1.0423 | +0.1120 | +0.1244 | 8 of 8 | worse | 0.7513 | +0.0918 | worse |
| No time-scale emb. | 0.9262 | -0.0041 | -0.0024 | 4 of 8 | no clear difference | 0.6575 | -0.0020 | no clear difference |
| TimesFM patch emb. | 0.9324 | +0.0021 | +0.0010 | 4 of 8 | no clear difference | 0.6681 | +0.0086 | no clear difference |
| No sphere | 0.9425 | +0.0122 | +0.0005 | 5 of 8 | no clear difference | 0.6670 | +0.0075 | no clear difference |
| No convolution | 1.0083 | +0.0780 | +0.0715 | 8 of 8 | worse | 0.7157 | +0.0562 | worse |
| No DropKey | 0.9349 | +0.0046 | -0.0026 | 4 of 8 | no clear difference | 0.6648 | +0.0053 | no clear difference |
| No dropout | 0.9868 | +0.0565 | +0.0627 | 8 of 8 | worse | 0.7000 | +0.0405 | worse |
| No EMA teacher | 0.9574 | +0.0271 | +0.0192 | 8 of 8 | no clear difference | 0.6878 | +0.0283 | no clear difference |
| No SIGReg on e | 0.9409 | +0.0106 | +0.0080 | 7 of 8 | no clear difference | 0.6709 | +0.0114 | no clear difference |
| No SIGReg on h | 0.9494 | +0.0191 | +0.0222 | 8 of 8 | worse | 0.6873 | +0.0278 | no clear difference |
| No L_rep | 0.9583 | +0.0280 | +0.0074 | 6 of 8 | no clear difference | 0.6816 | +0.0221 | no clear difference |
| L_align at distance 1 (removes 3 of the 4 align terms) | 1.0277 | +0.0974 | +0.0895 | 8 of 8 | worse | 0.7602 | +0.1007 | worse |
| No EMA teacher, no L_rep | not scored yet | | +0.0161 | 6 of 6 | partial: worse | not scored yet | | partial: no clear difference |
| No SIGReg | not scored yet | | +0.0170 | 4 of 4 | partial: worse | not scored yet | | partial: worse |
