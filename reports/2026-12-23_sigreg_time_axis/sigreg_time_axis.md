# SIGReg along the time or the batch axis does not replace the EMA teacher

5 runs train [S64] (3 + 3 layers, width 64) with no EMA teacher, seed 1, and SIGReg of h along the time axis (T), along the batch axis (B), or along both plus SIGReg of the forecast residual. No run matches [S64]. Only run 3b at 40k is below the seasonal naive (GM-CRPS 0.95 to 0.98). Run 3b stopped at 50k.

![GM-MASE and GM-CRPS of the 5 runs and [S64] against the training step, at 3 contexts](plots/scores.png)

Each run moves h where its terms look. Run 1 gives almost the same h to all the series at a patch. In run 2, h almost does not change along the time in a series. Runs 3, 3b and 3c spread h on both axes, but none holds the scale of h: runs 3 and 3b grow it, and in run 3c it falls to 0.002.

![3 mean cosines of h, and its mean square per coordinate, against the training step](plots/latent_cosine.png)

The residual term of run 3 reads h at its own scale against f on the sphere: the model grew h, and its forecast gives the direction of h almost exactly (cos(h, f) 0.999 at 80k, the residual on the sphere 0.003). Run 3b corrects the term (r = sphere(h) - f), and run 3c also reads sphere(h) in the terms along T and B.

![L_align and the SIGReg terms of each run against the training step](plots/loss_terms.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
