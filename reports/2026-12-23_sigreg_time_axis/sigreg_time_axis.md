# SIGReg with no EMA teacher does not match [S64]

Only RSphere λ=1/41 (the residual on the sphere) improves with training. Its GM-CRPS ends below the seasonal naive. Twice the target residual variance makes RSphere λ=1/41 worse at 80k.

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
