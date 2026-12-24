**60k stop** of `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S128] = the recipe of run C at width 128 (8 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(128) = 11.31, after SIGReg; e and the query tokens not on the sphere); the trainer on cf-513au GPU 0 (the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S128] and [S64] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S128] at 60k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 60k | [S64] at 60k |
|---|---|---|---|
| 32,768 | 0.8545 / 0.5802 | 0.7889 / 0.5536 | 0.8981 / 0.6054 |
| 8,192 | 0.8517 / 0.5787 | 0.7973 / 0.5591 | 0.8975 / 0.6036 |
| 1,024 | 0.8988 / 0.6156 | 0.8613 / 0.6022 | 0.9567 / 0.6535 |

[S128] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 60k | GM-MASE | 0.8545 | 0.7889 | +0.0656 | worse |
| 32,768 | run C at 60k | GM-CRPS | 0.5802 | 0.5536 | +0.0266 | worse |
| 32,768 | [S64] at 60k | GM-MASE | 0.8545 | 0.8981 | -0.0436 | better |
| 32,768 | [S64] at 60k | GM-CRPS | 0.5802 | 0.6054 | -0.0252 | better |
| 8,192 | run C at 60k | GM-MASE | 0.8517 | 0.7973 | +0.0544 | worse |
| 8,192 | run C at 60k | GM-CRPS | 0.5787 | 0.5591 | +0.0196 | worse |
| 8,192 | [S64] at 60k | GM-MASE | 0.8517 | 0.8975 | -0.0458 | better |
| 8,192 | [S64] at 60k | GM-CRPS | 0.5787 | 0.6036 | -0.0249 | better |
| 1,024 | run C at 60k | GM-MASE | 0.8988 | 0.8613 | +0.0375 | worse |
| 1,024 | run C at 60k | GM-CRPS | 0.6156 | 0.6022 | +0.0134 | worse |
| 1,024 | [S64] at 60k | GM-MASE | 0.8988 | 0.9567 | -0.0579 | better |
| 1,024 | [S64] at 60k | GM-CRPS | 0.6156 | 0.6535 | -0.0379 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S128] at 60k, 32,768 | 0.8517 / 0.6273 | 0.8493 / 0.5301 | 0.8673 / 0.5179 |
| [S128] at 60k, 8,192 | 0.8478 / 0.6256 | 0.8464 / 0.5271 | 0.8671 / 0.5178 |
| [S128] at 60k, 1,024 | 0.8629 / 0.6397 | 0.9390 / 0.5961 | 0.9574 / 0.5751 |
| run C at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| run C at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| run C at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| [S64] at 60k, 32,768 | 0.9052 / 0.6584 | 0.8838 / 0.5505 | 0.8938 / 0.5345 |
| [S64] at 60k, 8,192 | 0.8980 / 0.6541 | 0.8878 / 0.5489 | 0.9058 / 0.5377 |
| [S64] at 60k, 1,024 | 0.9233 / 0.6787 | 1.0016 / 0.6370 | 1.0029 / 0.6072 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S128]: 10k 0.9332 / 0.6352, 20k 0.8752 / 0.5851, 40k 0.8615 / 0.5809, 80k 0.8443 / 0.5784.
