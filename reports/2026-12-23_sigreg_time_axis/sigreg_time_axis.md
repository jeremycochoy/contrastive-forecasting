# SIGReg on the time axis does not replace the EMA teacher

This run trains [S64] (3 + 3 layers, width 64, EMA teacher) for 80,000 steps, seed 1, with 2 changes: no EMA teacher, and SIGReg of h on the time axis.

![Scores](plots/scores.png)

The run is worse than the seasonal naive at each stop and context. At 80k, the prediction intervals become much worse, most in the short term, and the GM-CRPS goes up.

![Losses](plots/loss_terms.png)

![Latents](plots/latent_cosine.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
