# The GRN+EMA runs through training: forecast, reconstruction and loss

## Forecast and reconstruction

![Forecast and reconstruction through training](plots/forecast_and_reconstruction.png)

Grey (EMA 0.99995, 6 forecaster layers, stopped at 440k) has the lowest forecast MASE of the GRN runs: 1.0341 at 240k.
Magenta (the same with 3 forecaster layers) has its lowest MASE, 1.0723, at 140k.
Magenta, teal (magenta with the EMA 0.9998), TRQ (teal with the SIGReg window fix) and red are out of this figure, on the request of the user.
At 200k, the forecast MASE is 1.0467 for yellow (grey with the L_rep weight 0.1 at each step), 1.0351 for grey and 1.0879 for red (EMA 0.9998, the L_rep weight 0.03 at each step, depth j of L_align at the weight 1/2^j).
DGY (dark grey) is grey from its 240k save, with the learning rate annealed from 5.6e-5 to 0 by a cosine over 48k steps (the cooldown of a WSD schedule).
Its forecast MASE at 288k is 1.0238, the lowest of the report.
Its R scores at 288k are 0.0388 (transformer head) and 0.2000 (linear head), between the scores of grey at 240k (0.0304 and 0.1973) and at 300k (0.0429 and 0.2039).
Violet has its lowest forecast MASE, 1.0779, at 460k.
At 665k, the end of its training, it gets 1.0799 (1.0977 at 600k).
Its R scores at 665k are 0.0218 (transformer head) and 0.1323 (linear head).
Blue (violet with the L_rep weight 0.05 and the depth weights 1/2^j) gets 1.0693 at 140k with the normalised rollout of #446.
At 100k, it gets 1.1190 with the normalised rollout and 1.1435 with the raw rollout.
At 140k, with the raw rollout, grey gets 1.0414, yellow 1.0600 and violet 1.1169.
At 180k, blue gets 1.0482 with the normalised rollout.
At 200k, blue gets 1.0434 with the normalised rollout, its lowest score.
At 240k, blue gets 1.0512 (grey 1.0269, yellow 1.0257, violet 1.0614, all with the normalised rollout).
At 300k, blue gets 1.0504 (grey 1.0008, yellow 1.0245, violet 1.0684, all with the normalised rollout).
At 360k, blue gets 1.0848 (grey 1.0279, yellow 1.0330, violet 1.0606, all with the normalised rollout).
At 180k, with the raw rollout, grey gets 1.0421 and yellow 1.0537.
A light grey disc behind a point marks a bugged score, with the raw rollout.
The forecast panel also shows one run of the 40k grid at the data it saw, S256: width 64, 1 encoder and 3 forecaster layers, batch 256, lr 1e-3, L_rep 0.1.
The heatmap compares it with the other runs of the grid.
With the SIGReg target at a latent norm of about √64 = 8, S256 gets 1.3010 after 250 steps of batch 256 (1k on the axis), 1.0656 at 20k, 1.0481 at 40k steps of batch 256 (160k on the axis), 1.0309 at 60k (240k on the axis) and 1.0281 at 80k (320k on the axis).
S36 is S256 at width 384 with muP: 3 encoder and 6 forecaster layers, the SIGReg target at a latent norm of about √384 = 19.6, and 166k steps of batch 256 with the EMA ramp over the 166k steps.
It gets 1.2365 after 250 steps (1k on the axis), 1.0345 at 10k (40k on the axis), 1.0025 at 25k (100k on the axis), 0.9992 at 35k (140k on the axis), 1.0172 at 45k (180k on the axis), 1.0286 at 50k (200k on the axis), 0.9886 at 60k (240k on the axis), 0.9977 at 75k (300k on the axis), 0.9807 at 90k (360k on the axis), 0.9858 at 100k (400k on the axis), 0.9826 at 115k (460k on the axis), 0.9816 at 125k (500k on the axis) and 0.9905 at 150k (600k on the axis).
At 10k, its short, medium and long scores are 0.9384, 1.1893 and 1.1616, and MPE gets 1.0247.
At 25k, its short, medium and long scores are 0.9008, 1.1639 and 1.1429, and MPE gets 0.9841.
At 35k, they are 0.9086, 1.1411 and 1.1223.
At 45k, they are 0.9013, 1.1924 and 1.1911: the medium and long scores are higher than at 35k, and the training loss of the head is lower (0.1731 against 0.1736 over its last 1k steps).
At 50k, they are 0.9274, 1.1775 and 1.1787, and MPE gets 0.9831.
From 45k to 50k, the short score rises and the medium and long scores fall, and the training loss of the head falls to 0.1728.
At 60k, they are 0.8900, 1.1455 and 1.1233.
Its GM, 0.9886, is lower than at 35k, and the training loss of the head falls to 0.1723.
At 75k, they are 0.8950, 1.1572 and 1.1432, and MPE gets 0.9625.
At 90k, they are 0.8887, 1.1238 and 1.1079: its GM, 0.9807, is the lowest score of S36.
At 100k, they are 0.8867, 1.1418 and 1.1232, and MPE gets 0.9555.
At 115k, they are 0.8776, 1.1392 and 1.1393.
At 125k, they are 0.8737, 1.1412 and 1.1455, and MPE gets 0.9468.
At 150k, they are 0.8708, 1.1567 and 1.1886, and MPE gets 0.9405.
From 125k to 150k, the short score falls by 0.3%, and the medium and long scores rise by 1.4% and 3.8%.
SPH36 is S36 with the latent sphere, scored with the head path of #454: 1.2769 after 250 steps, 1.0856 at 10k, 0.9824 at 25k, 0.9856 at 35k, 1.0013 at 45k, 0.9796 at 50k, 0.9813 at 60k, 0.9829 at 75k, 0.9864 at 90k, 0.9804 at 100k, 0.9834 at 115k and 0.9866 at 125k.
An open marker shows its point after 250 steps: it comes from a second run with other random numbers than the run.
S24 is S36 with 2 encoder and 4 forecaster layers.
After 250 steps, it gets 1.2359 (S36 1.2365), from a save of the run itself.
At 10k, it gets 1.0478 (short 0.9367, medium 1.2213, long 1.2058).
At 25k, it gets 1.0152 (short 0.9358, medium 1.1371, long 1.1218).
At 35k, it gets 1.0298 (short 0.9261, medium 1.1822, long 1.1846).
From 25k to 35k, the medium and long scores of S24 rise and its short score falls, as for S36 from 35k to 45k.
At 45k, it gets 1.0294 (short 0.9219, medium 1.1811, long 1.1979).
At 50k, it gets 1.0784 (short 0.9263, medium 1.3171, long 1.3147).
Six configs give most of the rise from 45k: the medium and long horizons of electricity, m_dense and solar at the hourly frequency.
Their scores at 50k are 1.7 to 2.0 times their scores at 45k.
Without these six configs, the score rises by 0.9%.
At 60k, it gets 1.0594 (short 0.9226, medium 1.2584, long 1.2811).
The scores of the six configs fall from 50k, but they stay higher than at 45k.
Without the six configs, the score changes by 0.1% from 50k.
At 75k, it gets 1.0262 (short 0.8961, medium 1.2239, long 1.2271).
From 60k to 75k, the score falls by 3.1%, and by 3.0% without the six configs.
At 90k, it gets 1.0196 (short 0.8988, medium 1.1928, long 1.2125).
From 75k to 90k, the score falls by 0.6%, and by less than 0.1% without the six configs.
At 100k, it gets 1.0833 (short 0.9064, medium 1.3350, long 1.4021), its highest score after 250 steps.
From 90k to 100k, the score rises by 6.2%, and by 3.7% without the six configs.
Without the six configs, the medium scores rise by 7.0%, the long scores by 9.3% and the short scores by 0.9%.
S24 trained again from its 95k save after a restart of the box host at about 97.5k.
From 95k to 96k, its total loss and L_align are within 1% of the values before the restart, and the training loss of the head stays at 0.1722.
At 115k, it gets 1.0563 (short 0.8860, medium 1.2982, long 1.3622).
From 100k to 115k, the score falls by 2.5%, with or without the six configs.
At 125k, it gets 1.0215 (short 0.8833, medium 1.2136, long 1.2582).
From 115k to 125k, the score falls by 3.3%, and by 1.3% without the six configs.
At 150k, it gets 1.0219 (short 0.8834, medium 1.2225, long 1.2506).
From 125k to 150k, the score rises by less than 0.1%, and by 0.9% without the six configs.
At 166k, the end of its training, it gets 0.9998 (short 0.8823, medium 1.1692, long 1.1861), its lowest score, and MPE gets 0.9362.
From 150k to 166k, the score falls by 2.2%, and by 1.5% without the six configs: the medium and long scores fall by 3.0% and 4.0%, and the short score stays the same.
The scores after 250 steps come from a second run of the first 250 steps of S256 and of S36, with the same flags and seed: in each, the losses of steps 1 to 200 are equal to the losses of the run.
With the normalised rollout, the best stops of grey (1.0269 at 240k), yellow (1.0304 at 200k) and violet (1.0208 at 460k) are below blue at 180k (1.0482).
Grey at 200k gets 1.0215 with the normalised rollout, its lowest score.

## The 6 + 6 models: possibly the best architecture

![GM-Relative MASE of the width-320 6 + 6 runs and of their cooldowns](plots/w320_6p6_cooldowns.png)

The 6 + 6 models have 6 encoder layers and 6 forecaster layers.
At width 320, they have 15.5M parameters, and MPE has 14.4M.
At width 64, they have 1.0M parameters.
Each run has batch 256 and 166k steps: a warmup of 10k steps to 1e-3, then a constant rate of 1e-3.
Green at width 320 gets the lowest GM-Relative MASE of the 6 + 6 runs: 0.9260 at 150k.
At 50k, green gets 0.9325, and MPE gets 0.9831.
The lowest score of MPE is 0.9362, at 166k.
Light blue at width 320 gets 0.9313 at 150k and 0.9342 at 166k.
At width 64, light blue gets 0.9841 at 150k, and green gets 0.9854 at 75k.

L_align compares the rollout of the student with the teacher at different distances, with the cosine.
Green, light blue and grey give different weights to these distances:

- Green: the weight 10 at each distance from 1 to 4, thus the sum of the 4 terms. The total weight is 40.
- Light blue: the weight 20/2^(d-1) at each distance d from 1 to 32. The total weight is 40.
- Grey (grey-384, and the runs with the 32 distances of grey): the weight 10/d at each distance d from 1 to 32. The total weight is 40.6.

Thus, the three families keep the same total weight of L_align: approximately 40.
The tau 0.3 runs have no L_align and no L_rep.
They use the joint teacher fraction of PR #470: a contrastive loss, one InfoNCE at each rollout depth, with the temperature 0.3.

The conclusion of the user (11-27):

1. The family of light blue and grey (many distances, with weights that decrease with the distance) gives good scores, but it converges very slowly.
2. Green converges faster.
3. The important thing is to keep the total weight of L_align.
4. The contrastive models (tau 0.3) are promising, but their score diverges: it increases after a low point. It is not clear if this is a double descent or a misalignment of the objectives.
5. But these models learn very quickly. Sometimes they get their lowest score after only 50k steps.
6. Possibly these models scale with much less training: much fewer tokens for the same score.

The data for this conclusion:

- At width 320 and 50k, green gets 0.9325 and light blue gets 0.9545. Light blue gets 0.9330 at 75k.
- At width 64 and 75k, green gets 0.9854 and light blue gets 0.9981. Light blue gets its lowest score, 0.9841, at 150k.
- At width 384, with 2 encoder layers and 4 forecaster layers, tau 0.3 gets 0.9320 at 50k. This score is lower than the score of MPE at 166k. Then its score increases to 0.9497 at 166k.
- At width 320, tau 0.3 gets 0.9449 at 50k, 0.9512 at 75k, 0.9353 at 125k and 0.9394 at 166k.
- At width 64, tau 0.3 gets 1.0000 at 10k, 1.0195 at 50k and 0.9956 at 150k.

![GM-Relative MASE of green at width 320 and of its two cooldowns from 125k](plots/green320_cooldown_seeds.png)

Each cooldown starts from the 125k checkpoint of its run.
It divides the learning rate by 2 at each 4,114 steps, to 1e-6 at 166k.
The maximum difference between the two seeds of the green cooldown is 0.0053, at 150k (0.9368 and 0.9315).
At width 320 and 166k, the cooldown changes the score of green, light blue and tau 0.3 by less than this difference.
Green gets 0.9296 and 0.9324 with the cooldown (two seeds), and 0.9303 without it.
Light blue gets 0.9376 with the cooldown and 0.9342 without it.
Tau 0.3 gets 0.9358 with the cooldown and 0.9394 without it.
Only tau 0.3 with the 32 distances of grey gets a larger decrease: 0.9491 with the cooldown and 0.9646 without it.
At width 64, the cooldown decreases the score at 166k by 0.006 to 0.009 for each run.
With the cooldown, light blue at width 64 gets 0.9939 at 140k, 0.9901 at 150k and 0.9893 at 166k.
At 166k, the difference between the two seeds of the green cooldown is 0.004 or less on each horizon.
On the short horizons, they are lower than green without the cooldown (0.8366 and 0.8403 against 0.8499).
On the medium horizons, they are higher (1.0772 and 1.0783 against 1.0642).
On the long horizons, they are also higher (1.0575 and 1.0587 against 1.0308).
A second cooldown of green starts from the 100k checkpoint and divides the learning rate by 2 at each 6,623 steps.
It gets 0.9333 at 125k, 0.9382 at 150k and 0.9410 at 166k.
At 150k and 166k, its score is higher than the scores of the three other green runs: 0.9260 to 0.9368 at 150k, and 0.9296 to 0.9324 at 166k.
`results/scores_6p6.tsv` holds the GM-Relative MASE of each 6 + 6 run and of MPE at each stop, with the names of the runs.
It gives the score on the 97 configs and on the short, medium and long horizons.

## MPE at 2 times the data

![GM-Relative MASE of MPE and of MPE at 2 times the data](plots/mpe2x.png)

MPE 2x trains the model of MPE again with 2 times the training data: 332k steps, 2 times the 166k steps of MPE.
MPE 2x has 256 rows at each step, and MPE has 259.
The two runs use the schedule of Moirai: a warmup of 10k steps to 1e-3, then one cosine to 0 at the last step.
The two runs get the same scoring: the A2V strategy with the value heads of each run, on the 97 configs.
At 332k, MPE 2x gets 0.9275, its lowest score.
MPE gets its lowest score, 0.9362, at 166k.
At 332k, MPE 2x is lower than MPE at 166k on each horizon.
MPE 2x gets 0.8384 on the short horizons, 1.0455 on the medium horizons and 1.0719 on the long horizons.
MPE gets 0.8495, 1.0516 and 1.0751 on the same horizons.
MPE 2x gets 0.9629 at 166k.
At this step, its learning rate is approximately half of its peak, and the learning rate of MPE is 0.

Green at width 320 trains for 166k steps, half the steps of MPE 2x.
It gets its lowest score, 0.9260, at 150k, and 0.9303 at 166k.
Green is lower than MPE 2x on the long horizons, and higher on the medium horizons.
On the long horizons, green gets 1.0420 at 150k and 1.0308 at 166k, and MPE 2x gets 1.0719 at 332k.
On the medium horizons, green gets 1.0731 at 150k and 1.0642 at 166k, and MPE 2x gets 1.0455 at 332k.
`results/mpe2x_scores.tsv` holds the values of the figure.

## Pink: the teacher EMA 2 times slower

![GM-Relative MASE of pink with the teacher EMA 0.99995 and 0.999975, and of their cooldowns](plots/pink_ema.png)

Pink is the tau 0.3 run at width 384, with 2 encoder layers, 4 forecaster layers and the warmup.
Its teacher EMA starts at 0.99995 and increases linearly to 1.0 at 166k.
The second run is pink with the EMA start 0.999975 and the same increase to 1.0.
Thus, at the start, its teacher moves 2 times slower.
All the other flags are the same.
With the slower EMA, the GM-Relative MASE is higher at each stop, by 0.0020 to 0.0248.
Pink gets its lowest score, 0.9320, at 50k.
The slower EMA gets its lowest score, 0.9427, at 140k with the cooldown.
At 166k, the slower EMA gets 0.9517, and pink gets 0.9497 without the cooldown.
With the cooldown at 166k, pink gets 0.9379 and the slower EMA gets 0.9459 (a difference of 0.0080).
On the short horizons, the slower EMA is higher at each stop.
On the long horizons, the slower EMA is lower at 100k, 125k and 166k, and at each stop of the cooldown.
For example, it gets 1.0401 at 125k, and pink gets 1.0641.
Thus, a teacher EMA 2 times slower does not decrease the GM-Relative MASE of pink.
`results/pink_ema_scores.tsv` holds the values of the figure.

## Cosine schedule and cooldown at width 384

![GM-Relative MASE of green-384 with three schedules of the learning rate](plots/schedule_cosine_vs_cooldown.png)

A cosine to 0 does not beat the cooldown, with or without a warmup.
At 166k, the GM-Relative MASE is 0.9401 with the cooldown.
It is 0.9443 with the constant start and the cosine, and 0.9538 with the warmup and the cosine.
At 150k, these scores are 0.9380, 0.9408 and 0.9582.
The constant start with the cosine gets its lowest score, 0.9379, at 125k.
The cooldown gets its lowest score, 0.9380, at 150k.
At 166k, the cooldown gets the lowest score on the short horizons: 0.8394, against 0.8487 and 0.8519.
On the medium horizons, the constant start with the cosine gets the lowest score: 1.0912.
The cooldown gets 1.1007 and the warmup with the cosine 1.1073.
On the long horizons, the cooldown gets 1.0803, the constant start with the cosine 1.0808 and the warmup with the cosine 1.1046.

![The learning rate of the three schedules](plots/lr_three_arms.png)

The three runs train green-384: the 10-L-ALIGN loss at width 384, with 1 encoder and 5 forecaster layers.
Each run has batch 256 and 166k steps.
The warmup increases the rate linearly from 0 to 1e-3 in 10k steps.
Then one cosine decreases the rate to 0 at 166k (the schedule of Moirai).
The constant start keeps the rate at 1e-3 to 10k, then uses the same cosine.
The cooldown keeps the rate at 1e-3 to 125k.
Then it divides the rate by 2 at each 5k steps, to 166k: an exponential decrease in the last 25% of the steps.
The cooldown run starts from the 125k checkpoint of green-384, thus its points to 125k are the points of green-384.
`results/schedule_cosine_vs_cooldown_points.tsv` holds the values of the score figure.

## Learning rate

![Learning rate through training](plots/lr_schedule_099995.png)

The six GRN runs keep the learning rate at 5.6e-5 at each step.
MPE (Moirai) has batch 256 and a peak of 1e-3, and the figure shows its recipe with the peak at 5.6e-5.

## EMA momentum of the teacher

![Half-life of the teacher through training](plots/ema_schedule_099995.png)

The half-life of the teacher of magenta and grey is 13.9k steps at 1k and 33.6k steps at 391k.
The JEPA lines move the momentum to batch 64 with the EMA scaling rule of Busbridge and others (2023): `momentum ** (64 / batch size)`.
At batch 64, the half-life starts at 5.5k steps for I-JEPA and at 16.6k steps for V-JEPA.

## Parts of the total loss

![Parts of the total loss of magenta, red, brown, grey, yellow, violet, blue, orange, lime and pink](plots/loss_composition_099995.png)

From 11k, L_align at depths 1 to 3 is 78% to 80% of the total loss of magenta and grey.
For yellow, this part is 39% to 43% from 11k to 213k, and for red 30% to 32% from 11k to 191k.
The total loss of magenta decreases from 1.24 at 11k to 1.05 at 366k, and grey has its maximum, 1.94, at 124k.

## Loss terms

![Each term of the loss of yellow, magenta, grey and red](plots/loss_curves_099995.png)

From step 100, yellow keeps L_rep x its weight between 1.15 and 1.19 up to 209k, and red between 0.35 and 0.36 up to 188k.
L_align at depths 1 to 3 is 0.89 at 56k and 1.10 at 188k for yellow, 0.93 and 0.96 for magenta, 1.25 and 1.49 for grey, and 0.28 and 0.28 for red (with its depth weights).
At the same steps, L_align at depth 0 is 0.24 and 0.30 for yellow, 0.24 and 0.25 for magenta, 0.32 and 0.38 for grey, and 0.26 and 0.24 for red.

## Hyperparameter search

![muP grid at 20k steps](plots/mup_grid_heatmap.png)

Each cell is one run of 20k steps at width 64, with 3 encoder and 3 forecaster layers and the same seed.
The factors scale the init of the last layer's output weights (output factor) and of the patch encoder projections (input factor).
The best cell is lr 3.2e-4 with the output factor 0 and the input factor 0.3.

## The 40k grid and its second round

![The 40k grid and its second round](plots/grid40k_heatmap.png)

Each cell is one run of 40k steps at width 64, with 1 encoder layer, 3 forecaster layers, the flags of violet and the same seed.
The EMA momentum goes to 1.0 over the 40k steps.
Of the 6 cells, lr 1e-4 with the EMA start 0.99995 (the settings of violet) has the lowest score, 1.1888.
The EMA start 0.99995 is better than 0.999975 at each learning rate.
The second round starts from lr 1e-4 with the EMA start 0.99995.
A warmup of the learning rate to 1e-3 over 4k steps, then a cosine to 1e-4, gives 1.1823, the lowest score.
The losses of blue give 1.1891, and a cosine from 1e-4 to 1e-5 gives 1.2063.
At batch 128, the learning rates 1e-4, 2e-4, 4e-4 and 8e-4 give 1.2124, 1.1926, 1.1842 and 1.2434.
The lowest score is at 4e-4.
At batch 128, a warmup to 1e-3 over 4k steps, then a cosine to 4e-4, gives 1.1922.
The constant learning rate 4e-4 gives 1.1842.
The same run with the SIGReg window fix of #438 gives 1.2866.
In this run, SIGReg is about 16.4 from step 200 to 35.5k, 100 to 300 times L_align.
Between 35.5k and 36.5k, SIGReg falls to about 0.2.
The batch-256 runs keep the old SIGReg window.
They train with the normalised rollout feedback of #447, and their scores use the normalised rollout of #446.
At batch 256, the constant learning rates 4e-4, 8e-4, 1e-3 and 1.6e-3 give 1.0734, 1.0669, 1.0590 and 1.1225.
The lowest score is at 1e-3.
Compared with 8e-4, the score at 1e-3 is lower on the medium and long horizons (1.1605 and 1.1546 against 1.1852 and 1.1728).
At 1e-3, L_rep 0.05 gets 1.0936 at 40k (short 1.0114, medium 1.2092, long 1.2137), above L_rep 0.1 (1.0590).
Two runs at 1e-3 train now for 80k steps with the SIGReg window fix, with L_rep 0.1 and 0.05.
With the SIGReg window fix, SIGReg stays at about 8.2 per term on the latents of plain muP.
Each coordinate of a latent stays at about 1, so a latent has a norm of about √64 = 8.
The target of SIGReg is a variance of 1/64 per coordinate.
A start of the patch encoder near zero (`--mup-init-input 0.01`) and a linear ramp of the learning rate over 1k steps did not lower SIGReg.
The 80k runs now train with `--sigreg-latent-scale inv_sqrt_d`: the SIGReg target becomes a latent norm of about √64 = 8.
Only SIGReg changes: the model uses the latents as they are, and it stays plain muP.
In a test of 300 steps, SIGReg on the encoder output falls from 9.4 to 0.09 with this factor.
At 20k, the 80k run with L_rep 0.1 gets 1.0656 (short 0.9844, medium 1.1831, long 1.1811).
At 40k, it gets 1.0481 (short 0.9741, medium 1.1572, long 1.1500), the lowest score of the grid.
At 60k, it gets 1.0309 (short 0.9356, medium 1.1576, long 1.1836).
At 80k, it gets 1.0281 (short 0.9584, medium 1.1303, long 1.1238), in the right column of the heatmap.
With L_rep 0.05, the other 80k run gets 1.0770 at 40k (short 0.9769, medium 1.2063, long 1.2416).
At 80k, it gets 1.0347 (short 0.9351, medium 1.1755, long 1.1874), 0.0066 above the run with L_rep 0.1.
Its short score is lower: 0.9351 against 0.9584.
A third 80k run adds `--latent-sphere` to the L_rep 0.1 run (contrastive-forecasting #453): e, h and f go on one sphere of radius 8 after SIGReg.
In training, the encoder reads e on the sphere.
The first heads of this run read the encoder output of the raw e: contrastive-forecasting #454 puts e on the sphere in the head path too.
With the fixed head path, the run gets 1.0658 at 20k (short 0.9884, medium 1.1807, long 1.1724), 0.0002 above the run without the sphere.
At 40k, it gets 1.0559 (short 0.9508, medium 1.2049, long 1.2175), 0.0078 above the run without the sphere (1.0481).
With the sphere, the short score is lower (0.9508 against 0.9741), and the medium and long scores are higher (1.2049 against 1.1572, 1.2175 against 1.1500).
At 80k, it gets 1.0555 (short 0.9451, medium 1.2123, long 1.2276), 0.0274 above the run without the sphere (1.0281).
From 40k to 80k, the score of the run with the sphere changes by 0.0004, and the score of the run without it falls by 0.0200.
With the old head path, it got 1.0691 at 20k and 1.0610 at 40k.
The heatmap row gives the 40k and 80k scores of the fixed head path.

![Forecast of the batch-256 runs, with and without the latent sphere](plots/sphere_compare.png)

The figure compares the runs with the latent sphere and the same runs without it, at batch 256, with the scores of the fixed head path only: width 64 to 80k steps, and width 384 (S36) to 166k steps.
It also shows S24 (olive), S36 with 2 encoder and 4 forecaster layers.
The sphere run of width 384 gets 1.2769 after 250 steps and 1.0856 at 10k (short 0.9513, medium 1.2997, long 1.2817).
S36 gets 1.2365 and 1.0345 (short 0.9384, medium 1.1893, long 1.1616), then 1.0025 at 25k, 0.9992 at 35k, 1.0172 at 45k, 1.0286 at 50k, 0.9886 at 60k, 0.9977 at 75k, 0.9807 at 90k, 0.9858 at 100k, 0.9826 at 115k, 0.9816 at 125k and 0.9905 at 150k.
At 10k, the sphere run is 0.0511 higher, mostly on the medium and long horizons.
At 25k, it gets 0.9824 (short 0.8810, medium 1.1481, long 1.1179): 0.0201 lower than S36 and 0.0017 lower than MPE (0.9841).
At 35k, it gets 0.9856 (short 0.8894, medium 1.1327, long 1.1227), 0.0136 lower than S36.
At 45k, it gets 1.0013 (short 0.9065, medium 1.1457, long 1.1353), 0.0159 lower than S36.
At 50k, it gets 0.9796 (short 0.8787, medium 1.1304, long 1.1284): 0.0490 lower than S36 and 0.0035 lower than MPE (0.9831).
At 60k, it gets 0.9813 (short 0.8745, medium 1.1415, long 1.1407), 0.0073 lower than S36.
At 75k, it gets 0.9829 (short 0.8724, medium 1.1486, long 1.1496): 0.0148 lower than S36 and 0.0204 higher than MPE (0.9625).
At 90k, it gets 0.9864 (short 0.8816, medium 1.1431, long 1.1421), 0.0057 higher than S36.
It is the first stop after 10k where the sphere run is higher than S36.
At 100k, it gets 0.9804 (short 0.8735, medium 1.1456, long 1.1350): 0.0054 lower than S36 and 0.0249 higher than MPE (0.9555).
At 115k, it gets 0.9834 (short 0.8851, medium 1.1369, long 1.1205), 0.0008 higher than S36.
At 125k, it gets 0.9866 (short 0.8916, medium 1.1352, long 1.1175): 0.0050 higher than S36 and 0.0398 higher than MPE (0.9468).
The linear R head of SPH36, with the head path of #454, gets 0.1705 at 25k, 0.1735 at 35k, 0.1270 at 45k, 0.1410 at 50k, 0.1433 at 60k, 0.1411 at 75k, 0.1688 at 90k, 0.1372 at 100k, 0.1567 at 115k and 0.1328 at 125k (the linear R panel).
From 35k to 45k, its R score falls by 0.0465 and its forecast score rises by 0.0157.
From 45k to 50k, its R score rises by 0.0140 and its forecast score falls by 0.0217.
From 50k to 75k, its R score stays between 0.1410 and 0.1433, and its forecast score between 0.9796 and 0.9829.
From 75k to 90k, its R score rises by 0.0277 and its forecast score by 0.0035.
From 90k to 100k, its R score falls by 0.0316 and its forecast score by 0.0060.
From 100k to 115k, its R score rises by 0.0195 and its forecast score by 0.0030.
From 115k to 125k, its R score falls by 0.0239 and its forecast score rises by 0.0032.
The point of the sphere run after 250 steps comes from a second run of its first 250 steps on elisa, with torch 2.8.0.
The run trained on the box with torch 2.9.1, and the losses already differ at step 1 (55.33 and 55.42), so an open marker shows the point.
The heatmap has its row.
With the fixed rollout, batch 128 at 4e-4 gets 1.2440, and 1.1842 with the raw rollout (the middle column).
This run trained with the raw rollout feedback.
At 40k, the fixed rollout also gives higher scores for violet (1.1948 against 1.1430) and blue (1.2337 against 1.1944), the two muP runs with the flags of the grid.
The other scores of the grid use the raw rollout feedback, so compare a batch-256 score only with the other batch-256 scores.
The largest change is on m4_hourly: 2.29 for batch 256 at 8e-4, 4.89 for batch 128 at 4e-4 and 1.55 for MPE.

![Relative MASE per GIFT-Eval dataset](plots/grid40k_radar.png)

The radars give the relative MASE of each GIFT-Eval dataset, the geometric mean over its configs.
19 of the 28 datasets stay above 1 in each of the 6 cells.
The largest gaps to MPE are m4_hourly (4.87 for lr 1e-4 with the EMA start 0.99995, 1.55 for MPE), electricity (1.58 and 0.97) and solar (1.97 and 1.25).

![Learning rate and training losses of the second round](plots/grid40k_round2_dynamics.png)

This figure shows the learning rate and the training losses of the second round.
The decisions use the forecast MASE only.

## Forecast by horizon

| GM-Relative MASE | DGY, 288k | MPE, 166k | Moirai small 1.1-R |
|---|---|---|---|
| short horizon, 55 configs | 0.860 | 0.850 | 0.888 |
| medium horizon, 21 configs | 1.299 | 1.052 | 1.022 |
| long horizon, 21 configs | 1.273 | 1.075 | 1.035 |

At the short horizon, DGY is as good as MPE.
The gap to MPE is at the medium and long horizons, 10 and 15 times the short horizon.

![Forecasts of DGY and Moirai small on GIFT-Eval test windows](plots/forecast_examples.png)

On m4_hourly (48 hours), DGY and Moirai small both follow the daily cycle.
On electricity/H/long (720 hours), the median of DGY loses the daily cycle after the first patches, and Moirai small keeps it in window 5.

## Two kinds of collapse

The two figures come from session think-contrastive (scripts `latent_spectrum.py`, `plot_rank_vs_score.py`, `rollout_spread.py`, `plot_rollout_spread.py` and `causality_check.py`, which run on elisa from `/home/jupyter/cf_runs/qkgain_test`).

### Over long training

![Forecast and effective rank of the forecaster output through training](plots/rank_vs_score.png)

The effective rank is the exponential of the entropy of the normalised eigenvalues of the covariance of the forecaster output `f`, the features that the forecast head reads.
It comes from 62 real GIFT-Eval windows of 8 sources, the last 32 patches of each (`results/results_latent_spectrum_stops.tsv`).
In the run with the EMA from 0.98, the rank of `f` falls from 24.4 at 240k to 7.9 at 460k, and its forecast MASE rises by 0.072 from its best stop.
At 460k, the top direction holds 66% of the variance of `h` (13% at 240k).
In the run with the EMA from 0.99, the rank falls from 18.9 at 180k to between 10.5 and 12.8 from 460k, and its forecast MASE rises by 0.139 by 665k.
Grey and yellow keep a flat rank.
The rank of violet falls from 16.6 at 180k to 8.9 at 600k.
SIGReg did not see this collapse: its integration window was too narrow (PR #438 fixes it).

### Over a long forecast

![The iterated forecast of five models on electricity/H/long](plots/rollout_spread_electricity.png)

On electricity/H/long (45 future patches, 200 test windows, a context of 4096 values), the rolled latent of DGY has a cosine of 0.94 with the latent of the true future at patch 1, 0.74 at patch 10 and 0.72 at patch 45.
The one-step prediction from the true past stays between 0.91 and 0.94.
The change of the rolled latent from one patch to the next falls from 0.83 at patch 3 to 0.018 at patch 45, and the true future changes by about 0.93.
The norm of the rolled latent grows to 11.7 times the norm of the true latent.
So after about 10 patches the forecast stays on one latent, and the head decodes the same 16 values at each patch.
The five models show the same pattern (`results/results_rollout_c4096.tsv`, `results/results_rollout_c1024.tsv`, `results/results_rollout_m4.tsv`).
The rollout gives the raw forecaster output back to the forecaster, and L_align (a cosine) does not train the norm of `f`.

## Caveats of the forecast scores

Each forecast score of this report with a grey disc comes from the eval of this time:

- The official eval gives the backbone 1024 context values. The backbones trained on 4096.
- The forecast head trains on `f` only, and B4 decodes the encoder latent of the context and the rolled `f`.
- The rollout gives the raw forecaster output back to the forecaster.

Session think-contrastive fixes the second and the third point (#443, #446 and #447).
With the normalised rollout of #446, grey at 400k gets 1.0331 with 1024 context values and 1.0555 with 4096 values.
So the eval keeps 1024 values (#449).
With the normalised rollout, DGY at 288k gets 0.9928, violet at 460k 1.0208, grey at 240k 1.0269 and yellow at 200k 1.0304.
More stops get the normalised rollout on the box and on elisa: grey at 200k gets 1.0215 (raw rollout 1.0351), blue at 100k 1.1190 (raw rollout 1.1435), violet at 180k 1.0772 (raw rollout 1.1081) and violet at 200k 1.0818 (raw rollout 1.1117).
Grey at 300k gets 1.0008 with the normalised rollout (raw rollout 1.0370), its lowest score.
Yellow at 300k gets 1.0245 with the normalised rollout (raw rollout 1.0477).
Violet at 360k gets 1.0606 with the normalised rollout (raw rollout 1.0874).
Grey at 400k gets 1.0251 with the normalised rollout (raw rollout 1.0403).
Violet at 400k gets 1.0552 with the normalised rollout (raw rollout 1.0854).
Yellow at 240k gets 1.0257 with the normalised rollout (raw rollout 1.0490).
Violet at 240k gets 1.0614 with the normalised rollout (raw rollout 1.0913).
Yellow at 400k gets 1.0191 with the normalised rollout (raw rollout 1.0506), its lowest score.
Grey at 140k gets 1.0416 with the normalised rollout (raw rollout 1.0414).
Violet at 140k gets 1.0950 with the normalised rollout (raw rollout 1.1169).
Yellow at 360k gets 1.0330 with the normalised rollout (raw rollout 1.0623).
Grey at 100k gets 1.0523 with the normalised rollout (raw rollout 1.0442).
At this stop the normalised rollout gives the higher score, the first stop where it does by more than 0.001.
Yellow at 140k gets 1.0375 with the normalised rollout (raw rollout 1.0600).
Grey at 40k gets 1.0672 with the normalised rollout (raw rollout 1.0864).
Violet at 100k gets 1.1030 with the normalised rollout (raw rollout 1.1379).
Grey at 360k gets 1.0279 with the normalised rollout (raw rollout 1.0438).
Yellow at 460k gets 1.0248 with the normalised rollout (raw rollout 1.0508).
Violet at 300k gets 1.0684 with the normalised rollout (raw rollout 1.1043).
Grey at 1k gets 1.3061 with the normalised rollout (raw rollout 1.2802).
For grey, the normalised rollout gives higher scores at 1k and 100k, about the same score at 140k, and lower scores from 180k on.
Violet at 1k gets 1.3273 with the normalised rollout (raw rollout 1.2903).
Yellow at 1k gets 1.2973 with the normalised rollout (raw rollout 1.2732).
Blue at 1k gets 1.3297 with the normalised rollout (raw rollout 1.3023).
At 1k, the normalised rollout gives a higher score for each of grey, yellow, violet and blue.
Lime at 400k gets 1.0508 with the normalised rollout (raw rollout 1.0697), below violet at 400k (1.0552).
Lime at 360k gets 1.0574 with the normalised rollout (raw rollout 1.0790), below violet at 360k (1.0606).
Lime at 460k gets 1.0520 with the normalised rollout (raw rollout 1.0839), above violet (1.0208) and yellow (1.0248) at 460k.
Lime at 300k gets 1.0590 with the normalised rollout (raw rollout 1.0861), below violet at 300k (1.0684).
Lime at 600k gets 1.0572 with the normalised rollout (raw rollout 1.0977).
With the raw rollout, the score of lime rises after 400k (1.0697, 1.0839 and 1.0977 at 400k, 460k and 600k).
With the normalised rollout, it stays near 1.05: 1.0508, 1.0520 and 1.0572.
Yellow at 100k gets 1.0461 with the normalised rollout (raw rollout 1.0754).
Violet at 40k gets 1.1948 with the normalised rollout (raw rollout 1.1430).
Yellow at 40k gets 1.0655 with the normalised rollout (raw rollout 1.1053).
Blue at 40k gets 1.2337 with the normalised rollout (raw rollout 1.1944).
At 40k, the normalised rollout gives higher scores for violet and blue, and lower scores for grey and yellow.
At 180k, the stop of a low score of blue, the normalised rollout gives grey 1.0265 (raw rollout 1.0421), yellow 1.0399 (raw rollout 1.0537), blue 1.0482 and violet 1.0772.
Violet at 665k gets 1.0175 with the normalised rollout (raw rollout 1.0799), its lowest score, below its 1.0208 at 460k.
Violet at 600k gets 1.0208 with the normalised rollout (raw rollout 1.0977).
With the raw rollout, the score of violet rises after 460k (1.0779, 1.0977 and 1.0799 at 460k, 600k and 665k).
With the normalised rollout, it does not rise: 1.0208 at 460k and at 600k, and 1.0175 at 665k.
With the raw rollout, the same heads give 1.0238, 1.0779, 1.0341 and 1.0467.
In the line of each run, the score of the normalised rollout replaces the score of the raw rollout at each rescored stop (results/best_stop_rescores.tsv).
At the other stops, the lines give the scores of the raw rollout, and a light grey disc marks each of these points.
A box at the lower left of the forecast panel gives the lowest score of each run with the normalised rollout.
No value is written next to a point, because a value can hide the points near it.
In the forecast panel, the points with the normalised rollout lie over every line, and a small core of each other point lies over them, so that two runs with almost the same score at a stop both show.
Where a point with the normalised rollout lies less than 0.0082 (the height of a marker) from a point of a run drawn after it at the same stop, it gets a larger marker.
Each such run makes it one size larger: at 240k, grey, yellow and S256 show as three nested markers.
