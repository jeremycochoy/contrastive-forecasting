# SIGReg with no EMA teacher does not match [S64]

At 80k, RSphere λ=1/41 (the residual on the sphere) has the best GM-MASE and GM-CRPS of the 7 runs at each context. Its GM-CRPS is below the seasonal naive at each context. RSphere λ=1/100 scores between λ=1/41 and λ=1/10 at each context: λ=1/41 keeps the best scores of the 4 values of λ.

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
