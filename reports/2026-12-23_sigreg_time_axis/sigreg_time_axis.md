# SIGReg with no EMA teacher does not match [S64]

RSphere λ=1/41 has the best 80k scores of the 7 runs from scratch. The 3 runs from an 80k save give no gain beyond the noise, and the detached target is worse than RSphere λ=1/41 at 40k.

![Forecast scores](plots/scores.png)

![Latent diagnostics](plots/latent_cosine.png)

![Training loss terms](plots/loss_terms.png)

![Weighted loss terms](plots/loss_parts.png)

[sigreg_time_axis.json](sigreg_time_axis.json)
