**20k stop** of `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S128] = the recipe of run C at width 128 (8 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(128) = 11.31, after SIGReg; e and the query tokens not on the sphere); the trainer on cf-513au GPU 0 (the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S128] and [S64] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S128] at 20k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 20k | [S64] at 20k |
|---|---|---|---|
| 32,768 | 0.8752 / 0.5851 | 0.8095 / 0.5507 | 0.9436 / 0.6499 |
| 8,192 | 0.8719 / 0.5827 | 0.8179 / 0.5556 | 0.9359 / 0.6447 |
| 1,024 | 0.9346 / 0.6329 | 0.8754 / 0.5962 | 1.0007 / 0.6850 |

[S128] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 20k | GM-MASE | 0.8752 | 0.8095 | +0.0657 | worse |
| 32,768 | run C at 20k | GM-CRPS | 0.5851 | 0.5507 | +0.0344 | worse |
| 32,768 | [S64] at 20k | GM-MASE | 0.8752 | 0.9436 | -0.0684 | better |
| 32,768 | [S64] at 20k | GM-CRPS | 0.5851 | 0.6499 | -0.0648 | better |
| 8,192 | run C at 20k | GM-MASE | 0.8719 | 0.8179 | +0.0540 | worse |
| 8,192 | run C at 20k | GM-CRPS | 0.5827 | 0.5556 | +0.0271 | worse |
| 8,192 | [S64] at 20k | GM-MASE | 0.8719 | 0.9359 | -0.0640 | better |
| 8,192 | [S64] at 20k | GM-CRPS | 0.5827 | 0.6447 | -0.0620 | better |
| 1,024 | run C at 20k | GM-MASE | 0.9346 | 0.8754 | +0.0592 | worse |
| 1,024 | run C at 20k | GM-CRPS | 0.6329 | 0.5962 | +0.0367 | worse |
| 1,024 | [S64] at 20k | GM-MASE | 0.9346 | 1.0007 | -0.0661 | better |
| 1,024 | [S64] at 20k | GM-CRPS | 0.6329 | 0.6850 | -0.0521 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S128] at 20k, 32,768 | 0.8678 / 0.6259 | 0.8796 / 0.5424 | 0.8905 / 0.5290 |
| [S128] at 20k, 8,192 | 0.8647 / 0.6239 | 0.8739 / 0.5383 | 0.8889 / 0.5273 |
| [S128] at 20k, 1,024 | 0.8879 / 0.6437 | 0.9915 / 0.6301 | 1.0075 / 0.6080 |
| run C at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| run C at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| run C at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| [S64] at 20k, 32,768 | 0.9402 / 0.6959 | 0.9341 / 0.5970 | 0.9623 / 0.5914 |
| [S64] at 20k, 8,192 | 0.9313 / 0.6910 | 0.9248 / 0.5903 | 0.9596 / 0.5873 |
| [S64] at 20k, 1,024 | 0.9638 / 0.7123 | 1.0460 / 0.6643 | 1.0563 / 0.6374 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S128]: 10k 0.9332 / 0.6352, 40k 0.8615 / 0.5809, 60k 0.8545 / 0.5802, 80k 0.8443 / 0.5784.
