# No EMA teacher, SIGReg on the time axis: worse than the seasonal naive

[S64] with these 2 changes, 80,000 steps, seed 1.

![Scores](plots/scores.png)

At 80k the short-term prediction intervals become worse (GM-MSIS 11.09, before 1.16 to 1.73, context 32,768): GM-CRPS 1.3233 (60k: 1.2196). At context 1,024, the medium and long GM-MSIS also increase (1.03 to 3.20, 0.89 to 2.40).

![Losses](plots/loss_terms.png)

![Latents](plots/latent_cosine.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
