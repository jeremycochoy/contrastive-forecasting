# SIGReg along the time and the batch axes does not replace the EMA teacher

No run matches [S64]. The 4 runs train the model of [S64] (3 + 3 layers, width 64) again, with no EMA teacher and seed 1. Each run uses SIGReg of h along the time axis (T) and along the batch axis (B), and SIGReg of the forecast residual r. RSphere compares h and the forecast f on the sphere of the forecaster. Clean compares them before the sphere and also applies SIGReg to f. λ is the share of SIGReg in the loss: λ × (the SIGReg terms) + (1 − λ) × L_align. Only RSphere λ=1/41 improves with training. Its GM-CRPS is below the seasonal naive from 40k on, and its GM-MASE stays above it.

![GM-MASE and GM-CRPS of the 4 runs and [S64] against the training step, at 3 contexts](plots/scores.png)

RSphere λ=1/2 is behind RSphere λ=1/41 at each context from 40k on. By GM-MASE, Clean λ=1/2 is at the level of Clean λ=1/41 from 20k on.

In RSphere λ=1/41, the 3 mean cosines of h rise together to 40k, then they stay near their 40k level, and the scale of h grows to about 12. In Clean λ=1/41, the cosine at lag 1 patch falls from 0.95 at 10k to 0.04 at 80k, and the scale of h stays at 2.2 to 2.4. At λ=1/2, the 2 runs hold the scale of h at 0.8 to 1.0, but the mean cosines of h stay near 0 on both axes from 20k on.

![3 mean cosines of h, and its mean square per coordinate, against the training step](plots/latent_cosine.png)

In Clean λ=1/41, f gives the direction of h almost exactly: cos(h, f) is 0.999 at 80k, and the mean square of h is 2.39 per coordinate against 0.94 for f. Thus r = h − f is almost a copy of h at a smaller length. In Clean λ=1/2, the forecast has no direction in common with h. On the sphere, r of RSphere λ=1/41 keeps a variance c of 0.21 to 0.23 from 55k on, a third of its target 0.72. The 3 trained models with the EMA teacher have c 0.65 to 0.77 at 80k.

![L_align and the SIGReg terms of each run against the training step](plots/loss_terms.png)

At λ=1/41, the weighted L_align is half of the loss at the first step. At 80k it is 0.4 % of the loss of Clean and 26 % of the loss of RSphere. At λ=1/2, it is 4 to 7 % of the loss at 80k.

![The weighted parts of the training loss of each run, stacked, against the training step](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
