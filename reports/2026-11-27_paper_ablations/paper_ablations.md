# Ablations of the reference recipe

![The GM-MASE of each ablation against the reference, at 166k steps and at the best checkpoint, with the certainty that it is worse](plots/ablation_gm_mase_166k_best.png)

The certainty that a change is worse is the share of 100,000 random draws of the GIFT-Eval datasets in which its score is above the mean of the two references. It does not include the noise of one training (the grey band), and the same GIFT-Eval scores select each best checkpoint.

![The GM-MASE of each ablation at each stop, with the two reference trainings](plots/ablation_gm_mase_steps.png)

![The GM-CRPS of each ablation against the reference, at 166k steps and at the best checkpoint, with the certainty that it is worse](plots/ablation_gm_crps_166k_best.png)

![The GM-CRPS of each ablation at each stop, with the two reference trainings](plots/ablation_gm_crps_steps.png)

![The reference, its second training and its cooldowns, and the size of the GM-MASE gaps between two scores of the same recipe](plots/noise_of_one_training.png)

From 35k to 45k steps, the reference (seed 1) used a stream module that the other trainings did not use.

![The same curves and gaps in GM-CRPS](plots/noise_of_one_training_crps.png)

![The parts of the training loss of each run](plots/loss_composition.png)

![The total and the SIGReg parts of the training loss, log scale](plots/loss_small_terms.png)

| Change | GM-MASE at 166k steps | GM-MASE gap at 166k steps (score minus the mean of the two references) | Mean GM-MASE gap from 50k steps on | Scored steps with GM-MASE above the mean of the two references | GM-MASE verdict (noise of one training: the largest gap between the two references from 50k steps on, 0.0189) | GM-CRPS at 166k steps | GM-CRPS gap at 166k steps (score minus the mean of the two references) | GM-CRPS verdict (noise of one training: 0.0132) |
|---|---|---|---|---|---|---|---|---|
| No synthetic series | 0.9301 | 0.0000 | -0.0038 | 3 of 8 | no clear difference | 0.6655 | +0.0030 | no clear difference |
| No crossfade series | 0.9285 | -0.0016 | -0.0017 | 3 of 8 | no clear difference | 0.6611 | -0.0014 | no clear difference |
| No mixup | 0.9366 | +0.0065 | +0.0031 | 5 of 8 | no clear difference | 0.6595 | -0.0030 | no clear difference |
| Instance normalization (the losses use only the anchors whose next patch follows the context, and the head target is the last 15 % to 50 % of the window, as in uni2ts) | 1.0423 | +0.1122 | +0.1218 | 8 of 8 | worse | 0.7513 | +0.0888 | worse |
| No time-scale embedding | 0.9262 | -0.0039 | -0.0051 | 3 of 8 | no clear difference | 0.6575 | -0.0050 | no clear difference |
| TimesFM patch embedding | 0.9324 | +0.0023 | -0.0017 | 2 of 8 | no clear difference | 0.6681 | +0.0056 | no clear difference |
| No sphere | 0.9425 | +0.0124 | -0.0021 | 4 of 8 | no clear difference | 0.6670 | +0.0045 | no clear difference |
| No convolution | 1.0083 | +0.0782 | +0.0689 | 8 of 8 | worse | 0.7157 | +0.0532 | worse |
| No DropKey | 0.9349 | +0.0048 | -0.0052 | 4 of 8 | no clear difference | 0.6648 | +0.0023 | no clear difference |
| No dropout | 0.9868 | +0.0567 | +0.0600 | 8 of 8 | worse | 0.7000 | +0.0375 | worse |
| No EMA teacher | 0.9574 | +0.0273 | +0.0166 | 8 of 8 | no clear difference | 0.6878 | +0.0253 | worse |
| No SIGReg on e | 0.9409 | +0.0108 | +0.0054 | 6 of 8 | no clear difference | 0.6709 | +0.0084 | no clear difference |
| No SIGReg on h | 0.9494 | +0.0193 | +0.0196 | 8 of 8 | no clear difference | 0.6873 | +0.0248 | no clear difference |
| No L_rep | 0.9583 | +0.0282 | +0.0047 | 6 of 8 | no clear difference | 0.6816 | +0.0191 | no clear difference |
| L_align at distance 1 (removes 3 of the 4 align terms) | 1.0277 | +0.0976 | +0.0868 | 8 of 8 | worse | 0.7602 | +0.0977 | worse |
| No EMA teacher, no L_rep | 0.9542 | +0.0241 | +0.0151 | 8 of 8 | no clear difference | 0.6802 | +0.0177 | no clear difference |
| No SIGReg | 0.9501 | +0.0200 | +0.0144 | 8 of 8 | no clear difference | 0.6730 | +0.0105 | no clear difference |

## Best checkpoint of each run

| Run | Best checkpoint (steps) | GM-MASE at the best checkpoint | GM-MASE gap (score minus the mean of the two references at their best checkpoints) | Certainty that GM-MASE is worse at the best checkpoint | Certainty that GM-MASE is worse at 166k steps | GM-CRPS at the best checkpoint | GM-CRPS gap (score minus the mean of the two references at their best checkpoints) | Certainty that GM-CRPS is worse at the best checkpoint | Certainty that GM-CRPS is worse at 166k steps |
|---|---|---|---|---|---|---|---|---|---|
| Reference, seed 1 | 150k | 0.9260 |  |  |  | 0.6575 |  |  |  |
| Reference, seed 2 (certainty: against seed 1) | 166k | 0.9299 |  | 72 % | 48 % | 0.6656 |  | 91 % | 86 % |
| No synthetic series | 150k | 0.9212 | -0.0068 | 6 % | 49 % | 0.6554 | -0.0062 | 10 % | 69 % |
| No crossfade series | 166k | 0.9285 | +0.0005 | 41 % | 40 % | 0.6611 | -0.0004 | 30 % | 41 % |
| No mixup | 150k | 0.9341 | +0.0061 | 79 % | 76 % | 0.6669 | +0.0054 | 63 % | 34 % |
| Instance normalization (the losses use only the anchors whose next patch follows the context, and the head target is the last 15 % to 50 % of the window, as in uni2ts) | 150k | 1.0225 | +0.0945 | 99.8 % | >99.9 % | 0.7078 | +0.0462 | 98.3 % | >99.9 % |
| No time-scale embedding | 166k | 0.9262 | -0.0017 | 33 % | 23 % | 0.6575 | -0.0040 | 21 % | 12 % |
| TimesFM patch embedding | 150k | 0.9314 | +0.0034 | 68 % | 64 % | 0.6691 | +0.0076 | 85 % | 83 % |
| No sphere | 125k | 0.9294 | +0.0014 | 58 % | 94 % | 0.6603 | -0.0012 | 29 % | 73 % |
| No convolution | 125k | 0.9994 | +0.0715 | >99.9 % | 99.9 % | 0.7057 | +0.0442 | 99.6 % | 99.6 % |
| No DropKey | 125k | 0.9232 | -0.0048 | 14 % | 73 % | 0.6574 | -0.0042 | 12 % | 67 % |
| No dropout | 150k | 0.9736 | +0.0456 | 99.8 % | >99.9 % | 0.6915 | +0.0299 | 99.1 % | 98.2 % |
| No EMA teacher | 150k | 0.9462 | +0.0183 | 99.9 % | >99.9 % | 0.6836 | +0.0220 | >99.9 % | >99.9 % |
| No SIGReg on e | 125k | 0.9307 | +0.0028 | 69 % | 87 % | 0.6702 | +0.0087 | 86 % | 86 % |
| No SIGReg on h | 100k | 0.9426 | +0.0147 | 99.8 % | 99.8 % | 0.6734 | +0.0119 | 99.9 % | >99.9 % |
| No L_rep | 100k | 0.9293 | +0.0013 | 67 % | 99.6 % | 0.6506 | -0.0109 | 14 % | 98.1 % |
| L_align at distance 1 (removes 3 of the 4 align terms) | 100k | 0.9962 | +0.0683 | 98.8 % | 99.2 % | 0.7262 | +0.0646 | 99.6 % | >99.9 % |
| No EMA teacher, no L_rep | 150k | 0.9441 | +0.0161 | >99.9 % | >99.9 % | 0.6732 | +0.0116 | 99.7 % | 99.4 % |
| No SIGReg | 75k | 0.9448 | +0.0169 | 99.7 % | 99.2 % | 0.6777 | +0.0161 | 98.5 % | 97.7 % |
