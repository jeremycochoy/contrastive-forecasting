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

| Change | GM-MASE at 166k steps | GM-MASE gap at 166k steps (score minus the mean of the two references) | Mean GM-MASE gap from 50k steps on | Scored steps with GM-MASE above the mean of the two references | GM-MASE verdict (noise of one training: the largest gap between the two references from 50k steps on, 0.0190) | GM-CRPS at 166k steps | GM-CRPS gap at 166k steps (score minus the mean of the two references) | GM-CRPS verdict (noise of one training: 0.0132) |
|---|---|---|---|---|---|---|---|---|
| No synthetic series | 0.9301 | +0.0000 | -0.0038 | 4 of 8 | no clear difference | 0.6655 | +0.0030 | no clear difference |
| No crossfade series | 0.9285 | -0.0016 | -0.0017 | 3 of 8 | no clear difference | 0.6611 | -0.0014 | no clear difference |
| No mixup | 0.9366 | +0.0065 | +0.0031 | 5 of 8 | no clear difference | 0.6595 | -0.0030 | no clear difference |
| Instance normalization (the losses use only the anchors whose next patch follows the context, and the head target is the last 15 % to 50 % of the window, as in uni2ts) | 1.0423 | +0.1122 | +0.1218 | 8 of 8 | worse | 0.7513 | +0.0887 | worse |
| No time-scale embedding | 0.9262 | -0.0039 | -0.0050 | 3 of 8 | no clear difference | 0.6575 | -0.0050 | no clear difference |
| TimesFM patch embedding | 0.9324 | +0.0023 | -0.0017 | 2 of 8 | no clear difference | 0.6681 | +0.0056 | no clear difference |
| No sphere | 0.9425 | +0.0124 | -0.0021 | 4 of 8 | no clear difference | 0.6670 | +0.0045 | no clear difference |
| No convolution | 1.0083 | +0.0782 | +0.0689 | 8 of 8 | worse | 0.7157 | +0.0532 | worse |
| No DropKey | 0.9349 | +0.0048 | -0.0052 | 4 of 8 | no clear difference | 0.6648 | +0.0022 | no clear difference |
| No dropout | 0.9868 | +0.0567 | +0.0600 | 8 of 8 | worse | 0.7000 | +0.0374 | worse |
| No EMA teacher | 0.9574 | +0.0273 | +0.0166 | 8 of 8 | no clear difference | 0.6878 | +0.0252 | worse |
| No SIGReg on e | 0.9409 | +0.0108 | +0.0054 | 6 of 8 | no clear difference | 0.6709 | +0.0084 | no clear difference |
| No SIGReg on h | 0.9494 | +0.0193 | +0.0196 | 8 of 8 | no clear difference | 0.6873 | +0.0248 | no clear difference |
| No L_rep | 0.9583 | +0.0282 | +0.0047 | 6 of 8 | no clear difference | 0.6816 | +0.0191 | no clear difference |
| L_align at distance 1 (removes 3 of the 4 align terms) | 1.0277 | +0.0976 | +0.0868 | 8 of 8 | worse | 0.7602 | +0.0977 | worse |
| No EMA teacher, no L_rep | 0.9542 | +0.0241 | +0.0151 | 8 of 8 | no clear difference | 0.6802 | +0.0177 | no clear difference |
| No SIGReg | 0.9501 | +0.0200 | +0.0144 | 8 of 8 | no clear difference | 0.6730 | +0.0105 | no clear difference |
