# SIGReg along the time or the batch axis does not replace the EMA teacher

3 runs train [S64] (3 + 3 layers, width 64) for 80,000 steps, seed 1, with no EMA teacher and SIGReg of h along the time axis (T), along the batch axis (B), or along both plus SIGReg of the forecast residual. Each run stays worse than the seasonal naive at each stop and context.

![GM-MASE and GM-CRPS of the 4 runs against the training step, at 3 contexts](plots/scores.png)

The first 2 runs collapse h on one axis. Along T, all the series get almost the same h at a patch. Along B, h almost does not change along the time in a series.

![3 mean cosines of h against the training step](plots/latent_cosine.png)

The run with the residual term spreads h on both axes, but it grows the scale of h: the mean square per coordinate is 2.38 at 80k ([S64]: 0.97). The term compares h at this scale with f on the sphere.

![L_align and the SIGReg terms of each run against the training step](plots/loss_terms.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
