**40k stop** of `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 40k | [S64] (the same size, L_align) at 40k | blue with the sphere (width 256, 6 + 6 layers) at 40k |
|---|---|---|---|
| 32,768 | 0.9502 / 0.6468 | 0.8899 / 0.6049 | 0.7766 / 0.5417 |
| 8,192 | 0.9385 / 0.6375 | 0.8888 / 0.6037 | 0.7833 / 0.5465 |
| 1,024 | 0.9798 / 0.6658 | 0.9584 / 0.6574 | 0.8619 / 0.5924 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] (the same size, L_align) at 40k | GM-MASE | 0.9502 | 0.8899 | +0.0603 | worse |
| 32,768 | [S64] (the same size, L_align) at 40k | GM-CRPS | 0.6468 | 0.6049 | +0.0419 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9502 | 0.7766 | +0.1736 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6468 | 0.5417 | +0.1051 | worse |
| 8,192 | [S64] (the same size, L_align) at 40k | GM-MASE | 0.9385 | 0.8888 | +0.0497 | worse |
| 8,192 | [S64] (the same size, L_align) at 40k | GM-CRPS | 0.6375 | 0.6037 | +0.0338 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9385 | 0.7833 | +0.1552 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6375 | 0.5465 | +0.0910 | worse |
| 1,024 | [S64] (the same size, L_align) at 40k | GM-MASE | 0.9798 | 0.9584 | +0.0214 | worse |
| 1,024 | [S64] (the same size, L_align) at 40k | GM-CRPS | 0.6658 | 0.6574 | +0.0084 | within noise |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9798 | 0.8619 | +0.1179 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6658 | 0.5924 | +0.0734 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9524 / 0.6908 | 0.9437 / 0.6069 | 0.9509 / 0.5799 |
| This run at 40k, 8,192 | 0.9428 / 0.6845 | 0.9286 / 0.5938 | 0.9372 / 0.5678 |
| This run at 40k, 1,024 | 0.9530 / 0.6905 | 1.0188 / 0.6596 | 1.0130 / 0.6111 |
| [S64] (the same size, L_align) at 40k, 32,768 | 0.9039 / 0.6624 | 0.8650 / 0.5450 | 0.8785 / 0.5291 |
| [S64] (the same size, L_align) at 40k, 8,192 | 0.8972 / 0.6581 | 0.8672 / 0.5453 | 0.8890 / 0.5330 |
| [S64] (the same size, L_align) at 40k, 1,024 | 0.9214 / 0.6796 | 1.0081 / 0.6436 | 1.0100 / 0.6158 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 1.0153 / 0.7022, 20k 1.0157 / 0.6919, 80k 0.9269 / 0.6316.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
