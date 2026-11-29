# The GRN+EMA runs through training: forecast, reconstruction and loss

## The 6 + 6 models: possibly the best architecture

![GM-Relative MASE of the width-320 6 + 6 runs and of their cooldowns](plots/w320_6p6_cooldowns.png)

The 6 + 6 models have 6 encoder layers and 6 forecaster layers.
L_align compares the rollout of the student with the teacher at different distances, with the cosine.
Green, light blue and grey give different weights to these distances:

- Green: the weight 10 at each distance from 1 to 4, thus the sum of the 4 terms. The total weight is 40.
- Light blue: the weight 20/2^(d-1) at each distance d from 1 to 32. The total weight is 40.
- Grey (grey-384, and the runs with the 32 distances of grey): the weight 10/d at each distance d from 1 to 32. The total weight is 40.6.

The tau 0.3 runs have no L_align and no L_rep.
They use the joint teacher fraction of PR #470: a contrastive loss, one InfoNCE at each rollout depth, with the temperature 0.3.

The conclusion of the user (11-27):

1. The family of light blue and grey (many distances, with weights that decrease with the distance) gives good scores, but it converges very slowly.
2. Green converges faster.
3. The important thing is to keep the total weight of L_align.
4. The contrastive models (tau 0.3) are promising, but their score diverges: it increases after a low point. It is not clear if this is a double descent or a misalignment of the objectives.
5. But these models learn very quickly. Sometimes they get their lowest score after only 50k steps.
6. Possibly these models scale with much less training: much fewer tokens for the same score.

![GM-Relative MASE of green at width 320 and of its two cooldowns from 125k](plots/green320_cooldown_seeds.png)

The two seeds of the green cooldown differ by 0.0053 at most.
At 166k, the cooldown from 125k changes the score of each width-320 run by less than this difference.
Only tau 0.3 with the 32 distances of grey changes more.

## MPE at 2 times the data

![GM-Relative MASE of MPE and of MPE at 2 times the data](plots/mpe2x.png)

Green at width 320 trains for half the steps of MPE 2x.
It gets 0.9260 at 150k and 0.9303 at 166k, and MPE 2x gets 0.9275 at 332k.
Green is lower than MPE 2x on the long horizons, and higher on the medium horizons.

## Pink: the teacher EMA 2 times slower

![GM-Relative MASE of pink with the teacher EMA 0.99995 and 0.999975, and of their cooldowns](plots/pink_ema.png)

A teacher EMA 2 times slower does not decrease the GM-Relative MASE of pink.

## Cosine schedule and cooldown at width 384

![GM-Relative MASE of green-384 with three schedules of the learning rate](plots/schedule_cosine_vs_cooldown.png)

The three runs train green at width 384, with 1 encoder and 5 forecaster layers.
A cosine to 0 does not beat the cooldown, with or without a warmup.

![The learning rate of the three schedules](plots/lr_three_arms.png)

## Forecast and reconstruction

![Forecast and reconstruction through training](plots/forecast_and_reconstruction.png)

Six configs give most of the rise of S24 from 45k to 50k.
They are the medium and long horizons of electricity, m_dense and solar, at the hourly frequency.

## Learning rate

![Learning rate through training](plots/lr_schedule_099995.png)

MPE (Moirai) has batch 256 and a peak of 1e-3, and the figure shows its recipe with the peak at 5.6e-5.

## EMA momentum of the teacher

![Half-life of the teacher through training](plots/ema_schedule_099995.png)

The JEPA lines move the momentum to batch 64 with the EMA scaling rule of Busbridge and others (2023): `momentum ** (64 / batch size)`.

## Parts of the total loss

![Parts of the total loss of magenta, red, brown, grey, yellow, violet, blue, orange, lime and pink](plots/loss_composition_099995.png)

## Loss terms

![Each term of the loss of yellow, magenta, grey and red](plots/loss_curves_099995.png)

## Hyperparameter search

![muP grid at 20k steps](plots/mup_grid_heatmap.png)

Each cell is one run of 20k steps at width 64, with 3 encoder and 3 forecaster layers and the same seed.
The factors scale the init of the last layer's output weights (output factor) and of the patch encoder projections (input factor).

## The 40k grid and its second round

![The 40k grid and its second round](plots/grid40k_heatmap.png)

Each cell is one run of 40k steps at width 64, with 1 encoder and 3 forecaster layers.
All the cells use the flags of violet and the same seed.
The batch-256 rows train and get their scores with the fixed rollout, and the other rows with the raw rollout.
Thus, compare a batch-256 score only with the other batch-256 scores.

![Forecast of the batch-256 runs, with and without the latent sphere](plots/sphere_compare.png)

![Relative MASE per GIFT-Eval dataset](plots/grid40k_radar.png)

The radars give the relative MASE of each GIFT-Eval dataset, the geometric mean over its configs.

![Learning rate and training losses of the second round](plots/grid40k_round2_dynamics.png)

## Forecast by horizon

| GM-Relative MASE | DGY, 288k | MPE, 166k | Moirai small 1.1-R |
|---|---|---|---|
| short horizon, 55 configs | 0.876 | 0.850 | 0.888 |
| medium horizon, 21 configs | 1.158 | 1.052 | 1.022 |
| long horizon, 21 configs | 1.180 | 1.075 | 1.035 |

At the short horizon, DGY is 3% above MPE and below Moirai small.
The larger gaps to MPE are at the medium and long horizons, 10 and 15 times the short horizon.

![Forecasts of DGY and Moirai small on GIFT-Eval test windows](plots/forecast_examples.png)

On electricity/H/long (720 hours), the median of DGY loses the daily cycle after the first patches.
In window 5, Moirai small keeps it.

## Two kinds of collapse

### Over long training

![Forecast and effective rank of the forecaster output through training](plots/rank_vs_score.png)

The effective rank is the exponential of the entropy of the normalised eigenvalues of the covariance of the forecaster output `f`.
`f` holds the features that the forecast head reads.
In the runs with the EMA from 0.98 and from 0.99, the rank of `f` falls and the forecast score rises.
SIGReg did not see this collapse: its integration window was too narrow (PR #438 fixes it).

### Over a long forecast

![The iterated forecast of five models on electricity/H/long](plots/rollout_spread_electricity.png)

After about 10 patches, the forecast stays on one latent, and the head decodes the same 16 values at each patch.
The rollout gives the raw forecaster output back to the forecaster, and L_align (a cosine) does not train the norm of `f`.

## Caveats of the forecast scores

The eval gives the backbone 1024 context values, and the backbones trained on 4096.
In a test of grey at 400k, 4096 values give 1.0555, and 1024 values give 1.0331.

A light grey disc marks a score of the first eval, with two limits:

- The rollout gives the raw forecaster output back to the forecaster. The other scores use the normalised rollout of #446.
- The forecast head trains on `f` only, and B4 decodes the encoder latent of the context and the rolled `f`.

The last table of the annex gives the scores of the raw and of the normalised rollout at the same stops.

## Annex: the values of the figures

The tables give the values of the figures.
`scripts/annex_tables.py` writes them from the TSV files of `results/`, which also hold the values of the other figures.
`results/dgy_288k_normalised_config_mase.tsv` holds the MASE of DGY at 288k on each config, with the normalised rollout.

### The 6 + 6 runs, pink and MPE

| Run | Stop (k) | All 97 configs | Short | Medium | Long |
|---|---|---|---|---|---|
| MPE | 10 | 1.0247 | 0.9491 | 1.1268 | 1.1391 |
| MPE | 25 | 0.9841 | 0.9025 | 1.0921 | 1.1125 |
| MPE | 50 | 0.9831 | 0.8980 | 1.0984 | 1.1155 |
| MPE | 75 | 0.9625 | 0.8801 | 1.0692 | 1.0953 |
| MPE | 100 | 0.9555 | 0.8693 | 1.0721 | 1.0905 |
| MPE | 125 | 0.9468 | 0.8641 | 1.0569 | 1.0774 |
| MPE | 150 | 0.9405 | 0.8543 | 1.0556 | 1.0779 |
| MPE | 166 | 0.9362 | 0.8495 | 1.0516 | 1.0751 |
| width 320, green | 10 | 0.9863 | 0.8845 | 1.1349 | 1.1404 |
| width 320, green | 25 | 0.9510 | 0.8632 | 1.0925 | 1.0670 |
| width 320, green | 50 | 0.9325 | 0.8499 | 1.0638 | 1.0420 |
| width 320, green | 75 | 0.9336 | 0.8471 | 1.0748 | 1.0461 |
| width 320, green | 100 | 0.9345 | 0.8441 | 1.0825 | 1.0528 |
| width 320, green | 125 | 0.9412 | 0.8503 | 1.0845 | 1.0655 |
| width 320, green | 150 | 0.9260 | 0.8368 | 1.0731 | 1.0420 |
| width 320, green | 166 | 0.9303 | 0.8499 | 1.0642 | 1.0308 |
| width 320, green: cooldown from 125k, seed 1 | 140 | 0.9260 | 0.8388 | 1.0685 | 1.0399 |
| width 320, green: cooldown from 125k, seed 1 | 150 | 0.9368 | 0.8444 | 1.0800 | 1.0665 |
| width 320, green: cooldown from 125k, seed 1 | 166 | 0.9296 | 0.8366 | 1.0772 | 1.0575 |
| width 320, green: cooldown from 125k, seed 2 | 140 | 0.9274 | 0.8379 | 1.0752 | 1.0437 |
| width 320, green: cooldown from 125k, seed 2 | 150 | 0.9315 | 0.8371 | 1.0798 | 1.0631 |
| width 320, green: cooldown from 125k, seed 2 | 166 | 0.9324 | 0.8403 | 1.0783 | 1.0587 |
| width 320, green: cooldown from 100k | 125 | 0.9333 | 0.8393 | 1.0830 | 1.0622 |
| width 320, green: cooldown from 100k | 150 | 0.9382 | 0.8412 | 1.0898 | 1.0746 |
| width 320, green: cooldown from 100k | 166 | 0.9410 | 0.8434 | 1.0924 | 1.0799 |
| width 320, light blue | 10 | 0.9757 | 0.8802 | 1.1216 | 1.1119 |
| width 320, light blue | 25 | 0.9570 | 0.8605 | 1.1048 | 1.0950 |
| width 320, light blue | 50 | 0.9545 | 0.8586 | 1.0945 | 1.0986 |
| width 320, light blue | 75 | 0.9330 | 0.8416 | 1.0756 | 1.0603 |
| width 320, light blue | 100 | 0.9315 | 0.8452 | 1.0667 | 1.0492 |
| width 320, light blue | 125 | 0.9341 | 0.8487 | 1.0636 | 1.0542 |
| width 320, light blue | 150 | 0.9313 | 0.8449 | 1.0691 | 1.0466 |
| width 320, light blue | 166 | 0.9342 | 0.8446 | 1.0741 | 1.0582 |
| width 320, light blue: cooldown from 125k | 140 | 0.9336 | 0.8472 | 1.0662 | 1.0544 |
| width 320, light blue: cooldown from 125k | 150 | 0.9313 | 0.8424 | 1.0708 | 1.0537 |
| width 320, light blue: cooldown from 125k | 166 | 0.9376 | 0.8509 | 1.0737 | 1.0556 |
| width 320, tau 0.3 | 10 | 0.9856 | 0.8973 | 1.1180 | 1.1113 |
| width 320, tau 0.3 | 25 | 0.9630 | 0.8745 | 1.1130 | 1.0726 |
| width 320, tau 0.3 | 50 | 0.9449 | 0.8623 | 1.0821 | 1.0484 |
| width 320, tau 0.3 | 75 | 0.9512 | 0.8592 | 1.1088 | 1.0652 |
| width 320, tau 0.3 | 100 | 0.9481 | 0.8564 | 1.0988 | 1.0680 |
| width 320, tau 0.3 | 125 | 0.9353 | 0.8548 | 1.0647 | 1.0401 |
| width 320, tau 0.3 | 150 | 0.9427 | 0.8473 | 1.1029 | 1.0653 |
| width 320, tau 0.3 | 166 | 0.9394 | 0.8451 | 1.0975 | 1.0607 |
| width 320, tau 0.3: cooldown from 125k | 140 | 0.9370 | 0.8470 | 1.0901 | 1.0494 |
| width 320, tau 0.3: cooldown from 125k | 150 | 0.9373 | 0.8444 | 1.0941 | 1.0555 |
| width 320, tau 0.3: cooldown from 125k | 166 | 0.9358 | 0.8442 | 1.0919 | 1.0505 |
| width 320, tau 0.3 with grey's 32 distances | 10 | 0.9982 | 0.9132 | 1.1182 | 1.1250 |
| width 320, tau 0.3 with grey's 32 distances | 25 | 0.9676 | 0.8804 | 1.0957 | 1.0945 |
| width 320, tau 0.3 with grey's 32 distances | 50 | 0.9658 | 0.8718 | 1.1066 | 1.1021 |
| width 320, tau 0.3 with grey's 32 distances | 75 | 0.9645 | 0.8776 | 1.1026 | 1.0805 |
| width 320, tau 0.3 with grey's 32 distances | 100 | 0.9665 | 0.8683 | 1.1171 | 1.1072 |
| width 320, tau 0.3 with grey's 32 distances | 125 | 0.9585 | 0.8604 | 1.1080 | 1.1000 |
| width 320, tau 0.3 with grey's 32 distances | 150 | 0.9663 | 0.8682 | 1.1166 | 1.1066 |
| width 320, tau 0.3 with grey's 32 distances | 166 | 0.9646 | 0.8684 | 1.1066 | 1.1074 |
| width 320, tau 0.3 with grey's 32 distances: cooldown from 125k | 140 | 0.9521 | 0.8616 | 1.0925 | 1.0779 |
| width 320, tau 0.3 with grey's 32 distances: cooldown from 125k | 150 | 0.9457 | 0.8552 | 1.0885 | 1.0696 |
| width 320, tau 0.3 with grey's 32 distances: cooldown from 125k | 166 | 0.9491 | 0.8601 | 1.0878 | 1.0716 |
| width 64, green | 10 | 1.0373 | 0.9479 | 1.1734 | 1.1609 |
| width 64, green | 25 | 1.0149 | 0.9234 | 1.1487 | 1.1486 |
| width 64, green | 50 | 1.0038 | 0.9065 | 1.1536 | 1.1409 |
| width 64, green | 75 | 0.9854 | 0.8987 | 1.1163 | 1.1072 |
| width 64, green | 100 | 0.9880 | 0.8954 | 1.1243 | 1.1233 |
| width 64, green | 125 | 0.9999 | 0.9004 | 1.1391 | 1.1550 |
| width 64, green | 150 | 0.9940 | 0.9056 | 1.1263 | 1.1197 |
| width 64, green | 166 | 1.0033 | 0.9042 | 1.1492 | 1.1499 |
| width 64, green: cooldown from 125k | 140 | 0.9942 | 0.9037 | 1.1307 | 1.1223 |
| width 64, green: cooldown from 125k | 150 | 0.9949 | 0.8999 | 1.1371 | 1.1320 |
| width 64, green: cooldown from 125k | 166 | 0.9949 | 0.9016 | 1.1343 | 1.1293 |
| width 64, light blue | 10 | 1.0065 | 0.9246 | 1.1274 | 1.1219 |
| width 64, light blue | 25 | 1.0004 | 0.9200 | 1.1252 | 1.1078 |
| width 64, light blue | 50 | 0.9972 | 0.9025 | 1.1417 | 1.1314 |
| width 64, light blue | 75 | 0.9981 | 0.9106 | 1.1302 | 1.1206 |
| width 64, light blue | 100 | 0.9904 | 0.8984 | 1.1276 | 1.1229 |
| width 64, light blue | 125 | 0.9905 | 0.9026 | 1.1244 | 1.1131 |
| width 64, light blue | 150 | 0.9841 | 0.8929 | 1.1260 | 1.1098 |
| width 64, light blue | 166 | 0.9956 | 0.9006 | 1.1419 | 1.1290 |
| width 64, light blue: cooldown from 125k | 140 | 0.9939 | 0.9027 | 1.1379 | 1.1170 |
| width 64, light blue: cooldown from 125k | 150 | 0.9901 | 0.9004 | 1.1313 | 1.1115 |
| width 64, light blue: cooldown from 125k | 166 | 0.9893 | 0.9014 | 1.1265 | 1.1083 |
| width 64, tau 0.3 | 10 | 1.0000 | 0.9178 | 1.1156 | 1.1221 |
| width 64, tau 0.3 | 25 | 1.0104 | 0.9139 | 1.1465 | 1.1584 |
| width 64, tau 0.3 | 50 | 1.0195 | 0.9308 | 1.1439 | 1.1531 |
| width 64, tau 0.3 | 75 | 1.0174 | 0.9267 | 1.1356 | 1.1642 |
| width 64, tau 0.3 | 100 | 1.0084 | 0.9264 | 1.1179 | 1.1361 |
| width 64, tau 0.3 | 125 | 0.9999 | 0.9237 | 1.1037 | 1.1152 |
| width 64, tau 0.3 | 150 | 0.9956 | 0.9188 | 1.1153 | 1.0966 |
| width 64, tau 0.3 | 166 | 1.0040 | 0.9205 | 1.1256 | 1.1243 |
| width 64, tau 0.3: cooldown from 125k | 140 | 0.9967 | 0.9201 | 1.1117 | 1.1019 |
| width 64, tau 0.3: cooldown from 125k | 150 | 0.9944 | 0.9132 | 1.1133 | 1.1098 |
| width 64, tau 0.3: cooldown from 125k | 166 | 0.9954 | 0.9187 | 1.1068 | 1.1043 |
| pink: width 384, 2 + 4, tau 0.3 | 10 | 0.9744 | 0.8853 | 1.1078 | 1.1017 |
| pink: width 384, 2 + 4, tau 0.3 | 25 | 0.9495 | 0.8652 | 1.0861 | 1.0589 |
| pink: width 384, 2 + 4, tau 0.3 | 50 | 0.9320 | 0.8553 | 1.0522 | 1.0337 |
| pink: width 384, 2 + 4, tau 0.3 | 75 | 0.9416 | 0.8486 | 1.0949 | 1.0632 |
| pink: width 384, 2 + 4, tau 0.3 | 100 | 0.9377 | 0.8489 | 1.0839 | 1.0525 |
| pink: width 384, 2 + 4, tau 0.3 | 125 | 0.9397 | 0.8459 | 1.0927 | 1.0641 |
| pink: width 384, 2 + 4, tau 0.3 | 150 | 0.9393 | 0.8497 | 1.0874 | 1.0554 |
| pink: width 384, 2 + 4, tau 0.3 | 166 | 0.9497 | 0.8527 | 1.1011 | 1.0861 |

### MPE and MPE 2x

| Run | Stop (k) | All 97 configs | Short | Medium | Long |
|---|---|---|---|---|---|
| MPE | 10 | 1.0247 | 0.9491 | 1.1268 | 1.1391 |
| MPE | 25 | 0.9841 | 0.9025 | 1.0921 | 1.1125 |
| MPE | 50 | 0.9831 | 0.8980 | 1.0984 | 1.1155 |
| MPE | 75 | 0.9625 | 0.8801 | 1.0692 | 1.0953 |
| MPE | 100 | 0.9555 | 0.8693 | 1.0721 | 1.0905 |
| MPE | 125 | 0.9468 | 0.8641 | 1.0569 | 1.0774 |
| MPE | 150 | 0.9405 | 0.8543 | 1.0556 | 1.0779 |
| MPE | 166 | 0.9362 | 0.8495 | 1.0516 | 1.0751 |
| MPE 2x | 10 | 1.0494 | 0.9706 | 1.1525 | 1.1722 |
| MPE 2x | 25 | 0.9966 | 0.9149 | 1.1062 | 1.1229 |
| MPE 2x | 50 | 0.9903 | 0.8979 | 1.1149 | 1.1367 |
| MPE 2x | 75 | 0.9730 | 0.8906 | 1.0846 | 1.1004 |
| MPE 2x | 100 | 0.9839 | 0.8984 | 1.1044 | 1.1125 |
| MPE 2x | 125 | 0.9671 | 0.8775 | 1.0925 | 1.1044 |
| MPE 2x | 150 | 0.9646 | 0.8769 | 1.0797 | 1.1061 |
| MPE 2x | 166 | 0.9629 | 0.8762 | 1.0797 | 1.0995 |
| MPE 2x | 200 | 0.9576 | 0.8698 | 1.0771 | 1.0953 |
| MPE 2x | 250 | 0.9388 | 0.8522 | 1.0505 | 1.0809 |
| MPE 2x | 300 | 0.9321 | 0.8422 | 1.0508 | 1.0782 |
| MPE 2x | 332 | 0.9275 | 0.8384 | 1.0455 | 1.0719 |

### Pink and the teacher EMA 2 times slower

| Run | Stop (k) | All 97 configs | Short | Medium | Long |
|---|---|---|---|---|---|
| pink, EMA 0.99995 | 10 | 0.9744 | 0.8853 | 1.1078 | 1.1017 |
| pink, EMA 0.99995 | 25 | 0.9495 | 0.8652 | 1.0861 | 1.0589 |
| pink, EMA 0.99995 | 50 | 0.9320 | 0.8553 | 1.0522 | 1.0337 |
| pink, EMA 0.99995 | 75 | 0.9416 | 0.8486 | 1.0949 | 1.0632 |
| pink, EMA 0.99995 | 100 | 0.9377 | 0.8489 | 1.0839 | 1.0525 |
| pink, EMA 0.99995 | 125 | 0.9397 | 0.8459 | 1.0927 | 1.0641 |
| pink, EMA 0.99995 | 150 | 0.9393 | 0.8497 | 1.0874 | 1.0554 |
| pink, EMA 0.99995 | 166 | 0.9497 | 0.8527 | 1.1011 | 1.0861 |
| pink, EMA 0.99995: cooldown | 140 | 0.9354 | 0.8374 | 1.0966 | 1.0664 |
| pink, EMA 0.99995: cooldown | 150 | 0.9389 | 0.8421 | 1.0978 | 1.0678 |
| pink, EMA 0.99995: cooldown | 166 | 0.9379 | 0.8401 | 1.0977 | 1.0692 |
| pink, EMA 0.999975 | 10 | 0.9890 | 0.9037 | 1.1232 | 1.1029 |
| pink, EMA 0.999975 | 25 | 0.9743 | 0.8933 | 1.0995 | 1.0838 |
| pink, EMA 0.999975 | 50 | 0.9491 | 0.8748 | 1.0709 | 1.0414 |
| pink, EMA 0.999975 | 75 | 0.9499 | 0.8607 | 1.0957 | 1.0664 |
| pink, EMA 0.999975 | 100 | 0.9472 | 0.8656 | 1.0841 | 1.0478 |
| pink, EMA 0.999975 | 125 | 0.9444 | 0.8645 | 1.0808 | 1.0401 |
| pink, EMA 0.999975 | 150 | 0.9505 | 0.8661 | 1.0893 | 1.0582 |
| pink, EMA 0.999975 | 166 | 0.9517 | 0.8607 | 1.1008 | 1.0707 |
| pink, EMA 0.999975: cooldown | 140 | 0.9427 | 0.8583 | 1.0841 | 1.0481 |
| pink, EMA 0.999975: cooldown | 150 | 0.9478 | 0.8624 | 1.0889 | 1.0567 |
| pink, EMA 0.999975: cooldown | 166 | 0.9459 | 0.8596 | 1.0863 | 1.0581 |

### Green at width 384 with three schedules

| Run | Stop (k) | All 97 configs | Short | Medium | Long |
|---|---|---|---|---|---|
| warmup 10k, then a cosine to 0 | 10 | 1.1173 | 0.9672 | 1.3516 | 1.3477 |
| warmup 10k, then a cosine to 0 | 25 | 0.9851 | 0.8776 | 1.1459 | 1.1459 |
| warmup 10k, then a cosine to 0 | 50 | 0.9840 | 0.8731 | 1.1455 | 1.1560 |
| warmup 10k, then a cosine to 0 | 75 | 0.9642 | 0.8570 | 1.1184 | 1.1320 |
| warmup 10k, then a cosine to 0 | 100 | 0.9610 | 0.8554 | 1.1175 | 1.1212 |
| warmup 10k, then a cosine to 0 | 125 | 0.9499 | 0.8464 | 1.1065 | 1.1030 |
| warmup 10k, then a cosine to 0 | 150 | 0.9582 | 0.8561 | 1.1152 | 1.1059 |
| warmup 10k, then a cosine to 0 | 166 | 0.9538 | 0.8519 | 1.1073 | 1.1046 |
| constant 1e-3 to 10k, then a cosine to 0 | 10 | 1.0056 | 0.9029 | 1.1623 | 1.1538 |
| constant 1e-3 to 10k, then a cosine to 0 | 25 | 1.0071 | 0.8958 | 1.1621 | 1.1859 |
| constant 1e-3 to 10k, then a cosine to 0 | 50 | 0.9872 | 0.8700 | 1.1521 | 1.1776 |
| constant 1e-3 to 10k, then a cosine to 0 | 75 | 0.9586 | 0.8594 | 1.1114 | 1.1009 |
| constant 1e-3 to 10k, then a cosine to 0 | 100 | 0.9400 | 0.8516 | 1.0797 | 1.0602 |
| constant 1e-3 to 10k, then a cosine to 0 | 125 | 0.9379 | 0.8460 | 1.0784 | 1.0685 |
| constant 1e-3 to 10k, then a cosine to 0 | 150 | 0.9408 | 0.8453 | 1.0871 | 1.0779 |
| constant 1e-3 to 10k, then a cosine to 0 | 166 | 0.9443 | 0.8487 | 1.0912 | 1.0808 |
| constant 1e-3, then the cooldown from 125k | 10 | 1.0227 | 0.9001 | 1.2018 | 1.2160 |
| constant 1e-3, then the cooldown from 125k | 25 | 0.9802 | 0.8801 | 1.1340 | 1.1232 |
| constant 1e-3, then the cooldown from 125k | 50 | 0.9863 | 0.8683 | 1.1545 | 1.1765 |
| constant 1e-3, then the cooldown from 125k | 75 | 0.9591 | 0.8685 | 1.1045 | 1.0800 |
| constant 1e-3, then the cooldown from 125k | 100 | 0.9546 | 0.8637 | 1.1018 | 1.0750 |
| constant 1e-3, then the cooldown from 125k | 125 | 0.9473 | 0.8540 | 1.1059 | 1.0644 |
| constant 1e-3, then the cooldown from 125k | 140 | 0.9444 | 0.8499 | 1.0982 | 1.0703 |
| constant 1e-3, then the cooldown from 125k | 150 | 0.9380 | 0.8430 | 1.0903 | 1.0673 |
| constant 1e-3, then the cooldown from 125k | 166 | 0.9401 | 0.8394 | 1.1007 | 1.0803 |

### The runs of the forecast and reconstruction figure and of the latent sphere figure

| Run | Step (k) | Data seen (k batch-64 steps) | Forecast (B4) | Rollout of the forecast eval | R, transformer head | R, linear head |
|---|---|---|---|---|---|---|
| GRY | 1 | 1 | 1.3061 | normalised | 0.0484 | 0.3034 |
| GRY | 40 | 40 | 1.0672 | normalised | 0.0494 | 0.2034 |
| GRY | 100 | 100 | 1.0523 | normalised | 0.0354 | 0.2023 |
| GRY | 140 | 140 | 1.0416 | normalised | 0.0420 | 0.1976 |
| GRY | 180 | 180 | 1.0265 | normalised | 0.0314 | 0.1977 |
| GRY | 200 | 200 | 1.0215 | normalised | 0.0325 | 0.1937 |
| GRY | 240 | 240 | 1.0269 | normalised | 0.0304 | 0.1973 |
| GRY | 300 | 300 | 1.0008 | normalised | 0.0429 | 0.2039 |
| GRY | 360 | 360 | 1.0279 | normalised | 0.0471 | 0.2003 |
| GRY | 400 | 400 | 1.0251 | normalised | 0.0455 | 0.2025 |
| DGY | 288 | 288 | 0.9928 | normalised | 0.0388 | 0.2000 |
| YEL | 1 | 1 | 1.2973 | normalised | 0.0687 | 0.3031 |
| YEL | 40 | 40 | 1.0655 | normalised | 0.0369 | 0.2134 |
| YEL | 100 | 100 | 1.0461 | normalised | 0.0333 | 0.2036 |
| YEL | 140 | 140 | 1.0375 | normalised | 0.0246 | 0.1966 |
| YEL | 180 | 180 | 1.0399 | normalised | 0.0253 | 0.1914 |
| YEL | 200 | 200 | 1.0304 | normalised | 0.0326 | 0.1894 |
| YEL | 240 | 240 | 1.0257 | normalised | 0.0255 | 0.1821 |
| YEL | 300 | 300 | 1.0245 | normalised | 0.0288 | 0.1803 |
| YEL | 360 | 360 | 1.0330 | normalised | 0.0333 | 0.1789 |
| YEL | 400 | 400 | 1.0191 | normalised | 0.0294 | 0.1764 |
| YEL | 460 | 460 | 1.0248 | normalised | 0.0294 | 0.1778 |
| VIO | 1 | 1 | 1.3273 | normalised | 0.0457 | 0.2208 |
| VIO | 40 | 40 | 1.1948 | normalised | 0.0392 | 0.1412 |
| VIO | 100 | 100 | 1.1030 | normalised | 0.0461 | 0.1344 |
| VIO | 140 | 140 | 1.0950 | normalised | 0.0275 | 0.1246 |
| VIO | 180 | 180 | 1.0772 | normalised | 0.0244 | 0.1111 |
| VIO | 200 | 200 | 1.0818 | normalised | 0.0223 | 0.1051 |
| VIO | 240 | 240 | 1.0614 | normalised | 0.0220 | 0.1022 |
| VIO | 300 | 300 | 1.0684 | normalised | 0.0188 | 0.0983 |
| VIO | 360 | 360 | 1.0606 | normalised | 0.0170 | 0.0959 |
| VIO | 400 | 400 | 1.0552 | normalised | 0.0178 | 0.0992 |
| VIO | 460 | 460 | 1.0208 | normalised | 0.0189 | 0.1080 |
| VIO | 600 | 600 | 1.0208 | normalised | 0.0197 | 0.1258 |
| VIO | 665 | 665 | 1.0175 | normalised | 0.0218 | 0.1323 |
| BLU | 1 | 1 | 1.3297 | normalised | 0.0442 | 0.2383 |
| BLU | 40 | 40 | 1.2337 | normalised | 0.0419 | 0.1539 |
| BLU | 100 | 100 | 1.1190 | normalised | 0.0467 | 0.1545 |
| BLU | 140 | 140 | 1.0693 | normalised | 0.0572 | 0.1540 |
| BLU | 180 | 180 | 1.0482 | normalised | 0.0441 | 0.1466 |
| BLU | 200 | 200 | 1.0434 | normalised | 0.0355 | 0.1381 |
| BLU | 240 | 240 | 1.0512 | normalised | 0.0322 | 0.1249 |
| BLU | 300 | 300 | 1.0504 | normalised | 0.0255 | 0.1120 |
| BLU | 360 | 360 | 1.0848 | normalised |  |  |
| ORA | 1 | 1 | 1.2728 | raw | 0.0387 | 0.2052 |
| ORA | 40 | 40 | 1.1793 | raw | 0.0399 | 0.1517 |
| ORA | 100 | 100 | 1.1412 | raw | 0.0506 | 0.1513 |
| ORA | 140 | 140 | 1.1380 | raw | 0.0481 | 0.1393 |
| ORA | 180 | 180 | 1.1267 | raw | 0.0438 | 0.1350 |
| ORA | 200 | 200 | 1.1157 | raw | 0.0452 | 0.1258 |
| ORA | 240 | 240 | 1.1044 | raw | 0.0233 | 0.1149 |
| LIM | 1 | 1 | 1.2952 | raw | 0.0357 | 0.2169 |
| LIM | 40 | 40 | 1.1555 | raw | 0.0447 | 0.1368 |
| LIM | 100 | 100 | 1.1486 | raw | 0.0332 | 0.1261 |
| LIM | 140 | 140 | 1.1318 | raw | 0.0519 | 0.1219 |
| LIM | 180 | 180 | 1.1155 | raw | 0.0277 | 0.1216 |
| LIM | 200 | 200 | 1.1108 | raw | 0.0253 | 0.1182 |
| LIM | 240 | 240 | 1.0986 | raw | 0.0249 | 0.1172 |
| LIM | 300 | 300 | 1.0590 | normalised | 0.0232 | 0.1091 |
| LIM | 360 | 360 | 1.0574 | normalised | 0.0240 | 0.1058 |
| LIM | 400 | 400 | 1.0508 | normalised | 0.0219 | 0.1054 |
| LIM | 460 | 460 | 1.0520 | normalised | 0.0236 | 0.1041 |
| LIM | 600 | 600 | 1.0572 | normalised | 0.0192 | 0.1081 |
| PNK | 1 | 1 | 1.2716 | raw | 0.0376 | 0.2510 |
| PNK | 40 | 40 | 1.1389 | raw | 0.0333 | 0.1799 |
| PNK | 100 | 100 | 1.1534 | raw | 0.0232 | 0.1496 |
| PNK | 140 | 140 | 1.1469 | raw | 0.0218 | 0.1389 |
| PNK | 180 | 180 | 1.1304 | raw | 0.0224 | 0.1409 |
| PNK | 200 | 200 | 1.1204 | raw | 0.0246 | 0.1351 |
| PNK | 240 | 240 | 1.1172 | raw | 0.0287 | 0.1384 |
| BRN | 1 | 1 | 1.2560 | raw | 0.0543 | 0.3225 |
| BRN | 40 | 40 | 1.0965 | raw | 0.0385 | 0.2223 |
| BRN | 100 | 100 | 1.0749 | raw | 0.0511 | 0.2187 |
| BRN | 140 | 140 | 1.0685 | raw | 0.0508 | 0.2169 |
| BRN | 180 | 180 | 1.0726 | raw | 0.0411 | 0.2137 |
| BRN | 200 | 200 | 1.0698 | raw | 0.0434 | 0.2176 |
| BRN | 240 | 240 | 1.0737 | raw | 0.0437 | 0.2222 |
| BRN | 300 | 300 | 1.0895 | raw | 0.0438 | 0.2214 |
| S256 | 0.25 | 1 | 1.3010 | normalised |  |  |
| S256 | 20 | 80 | 1.0656 | normalised |  |  |
| S256 | 40 | 160 | 1.0481 | normalised |  |  |
| S256 | 60 | 240 | 1.0309 | normalised |  |  |
| S256 | 80 | 320 | 1.0281 | normalised |  |  |
| S36 | 0.25 | 1 | 1.2365 | normalised |  |  |
| S36 | 10 | 40 | 1.0345 | normalised |  |  |
| S36 | 25 | 100 | 1.0025 | normalised |  |  |
| S36 | 35 | 140 | 0.9992 | normalised |  |  |
| S36 | 45 | 180 | 1.0172 | normalised |  |  |
| S36 | 50 | 200 | 1.0286 | normalised |  |  |
| S36 | 60 | 240 | 0.9886 | normalised |  |  |
| S36 | 75 | 300 | 0.9977 | normalised |  |  |
| S36 | 90 | 360 | 0.9807 | normalised |  |  |
| S36 | 100 | 400 | 0.9858 | normalised |  |  |
| S36 | 115 | 460 | 0.9826 | normalised |  |  |
| S36 | 125 | 500 | 0.9816 | normalised |  |  |
| S36 | 150 | 600 | 0.9905 | normalised |  |  |
| SPH36 | 0.25 | 1 | 1.2769 | normalised |  |  |
| SPH36 | 10 | 40 | 1.0856 | normalised |  |  |
| SPH36 | 25 | 100 | 0.9824 | normalised |  | 0.1705 |
| SPH36 | 35 | 140 | 0.9856 | normalised |  | 0.1735 |
| SPH36 | 45 | 180 | 1.0013 | normalised |  | 0.1270 |
| SPH36 | 50 | 200 | 0.9796 | normalised |  | 0.1410 |
| SPH36 | 60 | 240 | 0.9813 | normalised |  | 0.1433 |
| SPH36 | 75 | 300 | 0.9829 | normalised |  | 0.1411 |
| SPH36 | 90 | 360 | 0.9864 | normalised |  | 0.1688 |
| SPH36 | 100 | 400 | 0.9804 | normalised |  | 0.1372 |
| SPH36 | 115 | 460 | 0.9834 | normalised |  | 0.1567 |
| SPH36 | 125 | 500 | 0.9866 | normalised |  | 0.1328 |
| S24 | 0.25 | 1 | 1.2359 | normalised |  |  |
| S24 | 10 | 40 | 1.0478 | normalised |  |  |
| S24 | 25 | 100 | 1.0152 | normalised |  |  |
| S24 | 35 | 140 | 1.0298 | normalised |  |  |
| S24 | 45 | 180 | 1.0294 | normalised |  |  |
| S24 | 50 | 200 | 1.0784 | normalised |  |  |
| S24 | 60 | 240 | 1.0594 | normalised |  |  |
| S24 | 75 | 300 | 1.0262 | normalised |  |  |
| S24 | 90 | 360 | 1.0196 | normalised |  |  |
| S24 | 100 | 400 | 1.0833 | normalised |  |  |
| S24 | 115 | 460 | 1.0563 | normalised |  |  |
| S24 | 125 | 500 | 1.0215 | normalised |  |  |
| S24 | 150 | 600 | 1.0219 | normalised |  |  |
| S24 | 166 | 664 | 0.9998 | normalised |  |  |
| MPE | 10 | 40 | 1.0247 |  |  |  |
| MPE | 25 | 100 | 0.9841 |  |  |  |
| MPE | 50 | 200 | 0.9831 |  |  |  |
| MPE | 75 | 300 | 0.9625 |  |  |  |
| MPE | 100 | 400 | 0.9555 |  |  |  |
| MPE | 125 | 500 | 0.9468 |  |  |  |
| MPE | 150 | 600 | 0.9405 |  |  |  |
| MPE | 166 | 664 | 0.9362 |  |  |  |
| width 64 with the latent sphere | 20 | 80 | 1.0658 | normalised |  |  |
| width 64 with the latent sphere | 40 | 160 | 1.0559 | normalised |  |  |
| width 64 with the latent sphere | 80 | 320 | 1.0555 | normalised |  |  |

### The forecast scores of the raw and of the normalised rollout

| Run | Stop (k) | Normalised rollout | Raw rollout |
|---|---|---|---|
| GRY | 1 | 1.3061 | 1.2802 |
| GRY | 40 | 1.0672 | 1.0864 |
| GRY | 100 | 1.0523 | 1.0442 |
| GRY | 140 | 1.0416 | 1.0414 |
| GRY | 180 | 1.0265 | 1.0421 |
| GRY | 200 | 1.0215 | 1.0351 |
| GRY | 240 | 1.0269 | 1.0341 |
| GRY | 300 | 1.0008 | 1.0370 |
| GRY | 360 | 1.0279 | 1.0438 |
| GRY | 400 | 1.0251 | 1.0403 |
| DGY | 288 | 0.9928 | 1.0238 |
| YEL | 1 | 1.2973 | 1.2732 |
| YEL | 40 | 1.0655 | 1.1053 |
| YEL | 100 | 1.0461 | 1.0754 |
| YEL | 140 | 1.0375 | 1.0600 |
| YEL | 180 | 1.0399 | 1.0537 |
| YEL | 200 | 1.0304 | 1.0467 |
| YEL | 240 | 1.0257 | 1.0490 |
| YEL | 300 | 1.0245 | 1.0477 |
| YEL | 360 | 1.0330 | 1.0623 |
| YEL | 400 | 1.0191 | 1.0506 |
| YEL | 460 | 1.0248 | 1.0508 |
| VIO | 1 | 1.3273 | 1.2903 |
| VIO | 40 | 1.1948 | 1.1430 |
| VIO | 100 | 1.1030 | 1.1379 |
| VIO | 140 | 1.0950 | 1.1169 |
| VIO | 180 | 1.0772 | 1.1081 |
| VIO | 200 | 1.0818 | 1.1117 |
| VIO | 240 | 1.0614 | 1.0913 |
| VIO | 300 | 1.0684 | 1.1043 |
| VIO | 360 | 1.0606 | 1.0874 |
| VIO | 400 | 1.0552 | 1.0854 |
| VIO | 460 | 1.0208 | 1.0779 |
| VIO | 600 | 1.0208 | 1.0977 |
| VIO | 665 | 1.0175 | 1.0799 |
| BLU | 1 | 1.3297 | 1.3023 |
| BLU | 40 | 1.2337 | 1.1944 |
| BLU | 100 | 1.1190 | 1.1435 |
| LIM | 300 | 1.0590 | 1.0861 |
| LIM | 360 | 1.0574 | 1.0790 |
| LIM | 400 | 1.0508 | 1.0697 |
| LIM | 460 | 1.0520 | 1.0839 |
| LIM | 600 | 1.0572 | 1.0977 |
