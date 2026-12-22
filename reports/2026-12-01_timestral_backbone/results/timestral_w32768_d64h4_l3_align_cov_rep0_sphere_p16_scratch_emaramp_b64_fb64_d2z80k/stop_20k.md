**20k stop** of `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S64] = the recipe of run C at width 64 (4 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(64) = 8, after SIGReg; e and the query tokens not on the sphere); the trainer on elisa GPU 0 to 20k (the Hub stream), then on cf-513ar (a resume from the 20k pair, the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S64] and [S128] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S64] at 20k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 20k | [S128] at 20k |
|---|---|---|---|
| 32,768 | 0.9436 / 0.6499 | 0.8095 / 0.5507 | 0.8752 / 0.5851 |
| 8,192 | 0.9359 / 0.6447 | 0.8179 / 0.5556 | 0.8719 / 0.5827 |
| 1,024 | 1.0007 / 0.6850 | 0.8754 / 0.5962 | 0.9346 / 0.6329 |

[S64] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 20k | GM-MASE | 0.9436 | 0.8095 | +0.1341 | worse |
| 32,768 | run C at 20k | GM-CRPS | 0.6499 | 0.5507 | +0.0992 | worse |
| 32,768 | [S128] at 20k | GM-MASE | 0.9436 | 0.8752 | +0.0684 | worse |
| 32,768 | [S128] at 20k | GM-CRPS | 0.6499 | 0.5851 | +0.0648 | worse |
| 8,192 | run C at 20k | GM-MASE | 0.9359 | 0.8179 | +0.1180 | worse |
| 8,192 | run C at 20k | GM-CRPS | 0.6447 | 0.5556 | +0.0891 | worse |
| 8,192 | [S128] at 20k | GM-MASE | 0.9359 | 0.8719 | +0.0640 | worse |
| 8,192 | [S128] at 20k | GM-CRPS | 0.6447 | 0.5827 | +0.0620 | worse |
| 1,024 | run C at 20k | GM-MASE | 1.0007 | 0.8754 | +0.1253 | worse |
| 1,024 | run C at 20k | GM-CRPS | 0.6850 | 0.5962 | +0.0888 | worse |
| 1,024 | [S128] at 20k | GM-MASE | 1.0007 | 0.9346 | +0.0661 | worse |
| 1,024 | [S128] at 20k | GM-CRPS | 0.6850 | 0.6329 | +0.0521 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64] at 20k, 32,768 | 0.9402 / 0.6959 | 0.9341 / 0.5970 | 0.9623 / 0.5914 |
| [S64] at 20k, 8,192 | 0.9313 / 0.6910 | 0.9248 / 0.5903 | 0.9596 / 0.5873 |
| [S64] at 20k, 1,024 | 0.9638 / 0.7123 | 1.0460 / 0.6643 | 1.0563 / 0.6374 |
| run C at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| run C at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| run C at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| [S128] at 20k, 32,768 | 0.8678 / 0.6259 | 0.8796 / 0.5424 | 0.8905 / 0.5290 |
| [S128] at 20k, 8,192 | 0.8647 / 0.6239 | 0.8739 / 0.5383 | 0.8889 / 0.5273 |
| [S128] at 20k, 1,024 | 0.8879 / 0.6437 | 0.9915 / 0.6301 | 1.0075 / 0.6080 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64]: 10k 1.0282 / 0.7015, 40k 0.8899 / 0.6049, 60k 0.8981 / 0.6054, 80k 0.8909 / 0.6024.
