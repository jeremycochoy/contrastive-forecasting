# SIGReg with no EMA teacher does not match [S64]

RSphere λ=1/41 (the residual on the sphere) has the best GM-MASE and GM-CRPS of the 6 runs at 80k at each context, and its GM-CRPS at 80k is below the seasonal naive at each context. A larger λ (1/10 or 1/2) or a larger target c (1.44) gives worse scores at 80k at each context.

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
