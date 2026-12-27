# SIGReg with no EMA teacher does not match [S64]

Only RSphere λ=1/41 (the residual on the sphere) improves with training. Its GM-CRPS ends below the seasonal naive. RSphere λ=1/41 scores worse with twice the target residual variance (80k). At 80k, RSphere λ=1/10 scores between λ=1/41 and λ=1/2 at each context (GM-MASE 1.4665 against 1.1518 and 1.7034, context 32,768).

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
