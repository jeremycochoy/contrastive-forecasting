# Ablations of the reference recipe

![The GM-MASE of each ablation at 166k steps against the reference](plots/ablation_gm_mase_166k.png)

![The GM-MASE of each ablation at each stop, with the two reference trainings](plots/ablation_gm_mase_steps.png)

![The GM-CRPS of each ablation at 166k steps against the reference](plots/ablation_gm_crps_166k.png)

![The GM-CRPS of each ablation at each stop, with the two reference trainings](plots/ablation_gm_crps_steps.png)

![The reference, its second training and its cooldowns, and the size of the GM-MASE gaps between two scores of the same recipe](plots/noise_of_one_training.png)

From 35k to 45k steps, the reference (seed 1) used a stream module that the other trainings did not use.

![The same curves and gaps in GM-CRPS](plots/noise_of_one_training_crps.png)

![The parts of the training loss of each run](plots/loss_composition.png)

![The total and the SIGReg parts of the training loss, log scale](plots/loss_small_terms.png)

| Change | GM-MASE, 166k | Gap to the reference | Mean gap from 50k on | Stops above the reference | GM-MASE verdict (noise of one training: 0.0110) | GM-CRPS, 166k | Gap to the reference | GM-CRPS verdict (noise of one training: 0.0111) |
|---|---|---|---|---|---|---|---|---|
| No synthetic series | 0.9301 | -0.0002 | -0.0021 | 3 of 8 | no clear difference | 0.6655 | +0.0060 | no clear difference |
| No crossfade series | 0.9285 | -0.0018 | +0.0000 | 4 of 8 | no clear difference | 0.6611 | +0.0016 | no clear difference |
| No mixup | 0.9366 | +0.0063 | +0.0048 | 6 of 8 | no clear difference | 0.6595 | +0.0000 | no clear difference |
| Instance normalization (also changes the loss anchors, and trains the head on the uni2ts split) | 1.0423 | +0.1120 | +0.1235 | 8 of 8 | worse | 0.7513 | +0.0918 | worse |
| No time-scale emb. | 0.9262 | -0.0041 | -0.0033 | 4 of 8 | no clear difference | 0.6575 | -0.0020 | no clear difference |
| TimesFM patch emb. | 0.9324 | +0.0021 | +0.0000 | 3 of 8 | no clear difference | 0.6681 | +0.0086 | no clear difference |
| No sphere | 0.9425 | +0.0122 | -0.0004 | 5 of 8 | no clear difference | 0.6670 | +0.0075 | no clear difference |
| No convolution | 1.0083 | +0.0780 | +0.0706 | 8 of 8 | worse | 0.7157 | +0.0562 | worse |
| No DropKey | 0.9349 | +0.0046 | -0.0035 | 4 of 8 | no clear difference | 0.6648 | +0.0053 | no clear difference |
| No dropout | 0.9868 | +0.0565 | +0.0617 | 8 of 8 | worse | 0.7000 | +0.0405 | worse |
| No EMA teacher | 0.9574 | +0.0271 | +0.0183 | 8 of 8 | no clear difference | 0.6878 | +0.0283 | no clear difference |
| No SIGReg on e | 0.9409 | +0.0106 | +0.0071 | 6 of 8 | no clear difference | 0.6709 | +0.0114 | no clear difference |
| No SIGReg on h | 0.9494 | +0.0191 | +0.0213 | 8 of 8 | no clear difference | 0.6873 | +0.0278 | no clear difference |
| No L_rep | 0.9583 | +0.0280 | +0.0064 | 6 of 8 | no clear difference | 0.6816 | +0.0221 | no clear difference |
| L_align at distance 1 (removes 3 of the 4 align terms) | 1.0277 | +0.0974 | +0.0885 | 8 of 8 | worse | 0.7602 | +0.1007 | worse |
| No EMA teacher, no L_rep | 0.9542 | +0.0239 | +0.0168 | 8 of 8 | no clear difference | 0.6802 | +0.0207 | no clear difference |
| No SIGReg | not scored yet |  | +0.0138 | 5 of 5 | partial | not scored yet |  | partial |
