# SIGReg along the time or the batch axis does not replace the EMA teacher

No run matches [S64]. The 8 runs train the model of [S64] (3 + 3 layers, width 64) again, with no EMA teacher and seed 1. Each run uses SIGReg of h along the time axis (T), along the batch axis (B), or along both axes and on the forecast residual. 3Sphere@1 and 3Clean@1 repeat run 3b (3Sphere) and 3Clean with the coefficient of L_align at 1 in place of 40. Only run 3b has a GM-CRPS below the seasonal naive, from 40k on. Its GM-MASE stays above the seasonal naive.

![GM-MASE and GM-CRPS of the 8 runs and [S64] against the training step, at 3 contexts](plots/scores.png)

Run 1 gives almost the same h to all the series at a patch. In run 2, h almost does not change from patch to patch in a series. Runs 3 and 3c spread h on both axes. In run 3b, the 3 mean cosines of h rise together to 40k, then they stay near their 40k level. Runs 3, 3b, 3c and 3Clean do not hold the scale of h: it grows in runs 3, 3b and 3Clean and falls toward 0 in run 3c.

With L_align at 1, 3Sphere@1 and 3Clean@1 hold the scale of h near 1, but h has almost no correlation along T or across series. In 3Clean@1, the forecast has no direction in common with h. The scores of 3Sphere@1 do not improve after 10k and are far behind run 3b from 20k on. By GM-MASE, 3Clean@1 is at the level of 3Clean at each stop.

![3 mean cosines of h, and its mean square per coordinate, against the training step](plots/latent_cosine.png)

The residual term of run 3 compares h at its own scale with the forecast f on the sphere. The model grew the scale of h, and f gives the direction of h almost exactly. Run 3b compares sphere(h), h on the sphere of the forecaster, with f. Run 3c also uses sphere(h) in the terms along T and B. 3Clean compares h and f before the sphere, and also applies the terms along T and B to f. As in run 3, f in 3Clean gives the direction of h almost exactly, and the residual stays below its target variance.

![L_align and the SIGReg terms of each run against the training step](plots/loss_terms.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
