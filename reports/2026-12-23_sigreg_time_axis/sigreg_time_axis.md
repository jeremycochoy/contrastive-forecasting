# SIGReg with no EMA teacher does not match [S64]

At 80k, RSphere λ=1/41 (the residual on the sphere) has the best GM-MASE and GM-CRPS of the 7 runs at each context. Its GM-CRPS is below the seasonal naive at each context. At each context, the GM-MASE and the GM-CRPS of RSphere λ=1/100 are between those of λ=1/41 and those of λ=1/10.

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
