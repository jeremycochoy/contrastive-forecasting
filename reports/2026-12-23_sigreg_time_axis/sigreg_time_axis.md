# SIGReg with no EMA teacher does not match [S64]

At 80k, RSphere λ=1/41 (the residual on the sphere) has the best GM-MASE and GM-CRPS of the 7 runs from scratch at each context. At 10k, RSphere λ=1/100 has the best scores of these 7 runs, and from 40k on it is between λ=1/41 and λ=1/10. RSphere λ=1/41, new D2Z from 80k (the dashed red line): from the step 120k to the step 160k, each score is worse than at 80k (the control head, the same head setup).

![Scores](plots/scores.png)

![Latent and residual measures](plots/latent_cosine.png)

![Loss terms](plots/loss_terms.png)

![Loss parts, stacked](plots/loss_parts.png)

Details: [sigreg_time_axis.json](sigreg_time_axis.json).
