# SIGReg with no EMA teacher does not match [S64]

Only RSphere λ=1/41 (the residual on the sphere, SIGReg weight 1/41) improves with training. Its GM-CRPS ends below the seasonal naive. Its GM-MASE stays above it.

![GM-MASE and GM-CRPS](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Weighted loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
