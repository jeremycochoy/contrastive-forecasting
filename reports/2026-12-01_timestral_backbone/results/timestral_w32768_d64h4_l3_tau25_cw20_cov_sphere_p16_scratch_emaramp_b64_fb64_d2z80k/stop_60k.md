**60k stop** of `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 60k | [S64] (the same size, L_align) at 60k | blue with the sphere (width 256, 6 + 6 layers) at 60k |
|---|---|---|---|
| 32,768 | 0.9307 / 0.6327 | 0.8981 / 0.6054 | 0.7711 / 0.5341 |
| 8,192 | 0.9227 / 0.6260 | 0.8975 / 0.6036 | 0.7764 / 0.5382 |
| 1,024 | 0.9630 / 0.6529 | 0.9567 / 0.6535 | 0.8626 / 0.5895 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] (the same size, L_align) at 60k | GM-MASE | 0.9307 | 0.8981 | +0.0326 | worse |
| 32,768 | [S64] (the same size, L_align) at 60k | GM-CRPS | 0.6327 | 0.6054 | +0.0273 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.9307 | 0.7711 | +0.1596 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6327 | 0.5341 | +0.0986 | worse |
| 8,192 | [S64] (the same size, L_align) at 60k | GM-MASE | 0.9227 | 0.8975 | +0.0252 | worse |
| 8,192 | [S64] (the same size, L_align) at 60k | GM-CRPS | 0.6260 | 0.6036 | +0.0224 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.9227 | 0.7764 | +0.1463 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6260 | 0.5382 | +0.0878 | worse |
| 1,024 | [S64] (the same size, L_align) at 60k | GM-MASE | 0.9630 | 0.9567 | +0.0063 | within noise |
| 1,024 | [S64] (the same size, L_align) at 60k | GM-CRPS | 0.6529 | 0.6535 | -0.0006 | within noise |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.9630 | 0.8626 | +0.1004 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6529 | 0.5895 | +0.0634 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.9328 / 0.6769 | 0.9261 / 0.5941 | 0.9300 / 0.5645 |
| This run at 60k, 8,192 | 0.9231 / 0.6712 | 0.9187 / 0.5848 | 0.9259 / 0.5582 |
| This run at 60k, 1,024 | 0.9383 / 0.6835 | 0.9982 / 0.6340 | 0.9946 / 0.5965 |
| [S64] (the same size, L_align) at 60k, 32,768 | 0.9052 / 0.6584 | 0.8838 / 0.5505 | 0.8938 / 0.5345 |
| [S64] (the same size, L_align) at 60k, 8,192 | 0.8980 / 0.6541 | 0.8878 / 0.5489 | 0.9058 / 0.5377 |
| [S64] (the same size, L_align) at 60k, 1,024 | 0.9233 / 0.6787 | 1.0016 / 0.6370 | 1.0029 / 0.6072 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 32,768 | 0.7869 / 0.5818 | 0.7468 / 0.4860 | 0.7548 / 0.4691 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 8,192 | 0.7857 / 0.5816 | 0.7552 / 0.4913 | 0.7737 / 0.4810 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 1,024 | 0.8163 / 0.6034 | 0.9224 / 0.5840 | 0.9319 / 0.5600 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 1.0153 / 0.7022, 20k 1.0157 / 0.6919, 40k 0.9502 / 0.6468, 80k 0.9269 / 0.6316.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
