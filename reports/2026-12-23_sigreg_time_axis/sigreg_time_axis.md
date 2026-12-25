# SIGReg along the time or the batch axis does not replace the EMA teacher

No run matches [S64]. The 5 runs train the model of [S64] (3 + 3 layers, width 64) again, with no EMA teacher and seed 1. Each run uses SIGReg of h along the time axis (T), along the batch axis (B), or along both axes and on the forecast residual. Only run 3b (3Sphere) has a GM-CRPS below the seasonal naive, from 40k on. Its GM-MASE stays above it.

![GM-MASE and GM-CRPS of the 5 runs and [S64] against the training step, at 3 contexts](plots/scores.png)

Run 1 gives almost the same h to all the series at a patch. In run 2, h almost does not change from patch to patch in a series. Runs 3 and 3c spread h on both axes. In run 3b, the 3 cosines rise together to 60k and decrease at 80k. Runs 3, 3b and 3c do not hold the scale of h: it grows in run 3 and falls toward 0 in run 3c. In run 3b, it grows to about 12 at 30k and then stays level to 80k.

![3 mean cosines of h, and its mean square per coordinate, against the training step](plots/latent_cosine.png)

The residual term of run 3 compares h at its own scale with the forecast f on the sphere. The model grew the scale of h, and f gives the direction of h almost exactly. Run 3b compares sphere(h), h on the sphere of the forecaster, with f. Run 3c also uses sphere(h) in the terms along T and B.

![L_align and the SIGReg terms of each run against the training step](plots/loss_terms.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
