**20k stop** of `timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64+Lrep] = the FLAGS of [S64] with `--rep-weight 1 --rep-positive constant`. L_rep has the weight 1. Its positive is the cosine 1 with no gradient, thus L_rep pushes the negatives only. Width 64 (4 heads of 16), 369,611 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 1 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64+Lrep], and of f2c21236 for [S64].

| Context | [S64+Lrep] at 20k | [S64] (L_rep weight 0) at 20k |
|---|---|---|
| 32,768 | 0.9344 / 0.6386 | 0.9436 / 0.6499 |
| 8,192 | 0.9269 / 0.6343 | 0.9359 / 0.6447 |
| 1,024 | 0.9982 / 0.6842 | 1.0007 / 0.6850 |

[S64+Lrep] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] at 20k | GM-MASE | 0.9344 | 0.9436 | -0.0092 | within noise |
| 32,768 | [S64] at 20k | GM-CRPS | 0.6386 | 0.6499 | -0.0113 | better |
| 8,192 | [S64] at 20k | GM-MASE | 0.9269 | 0.9359 | -0.0090 | within noise |
| 8,192 | [S64] at 20k | GM-CRPS | 0.6343 | 0.6447 | -0.0104 | within noise |
| 1,024 | [S64] at 20k | GM-MASE | 0.9982 | 1.0007 | -0.0025 | within noise |
| 1,024 | [S64] at 20k | GM-CRPS | 0.6842 | 0.6850 | -0.0008 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64+Lrep] at 20k, 32,768 | 0.9499 / 0.6967 | 0.9096 / 0.5749 | 0.9195 / 0.5649 |
| [S64+Lrep] at 20k, 8,192 | 0.9393 / 0.6905 | 0.9057 / 0.5722 | 0.9161 / 0.5631 |
| [S64+Lrep] at 20k, 1,024 | 0.9611 / 0.7112 | 1.0473 / 0.6663 | 1.0508 / 0.6347 |
| [S64] at 20k, 32,768 | 0.9402 / 0.6959 | 0.9341 / 0.5970 | 0.9623 / 0.5914 |
| [S64] at 20k, 8,192 | 0.9313 / 0.6910 | 0.9248 / 0.5903 | 0.9596 / 0.5873 |
| [S64] at 20k, 1,024 | 0.9638 / 0.7123 | 1.0460 / 0.6643 | 1.0563 / 0.6374 |

[S64+Lrep] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S64] at 20k, 32,768 | +0.0097 / +0.0008 | -0.0245 / -0.0221 | -0.0428 / -0.0265 |
| [S64] at 20k, 8,192 | +0.0080 / -0.0005 | -0.0191 / -0.0181 | -0.0435 / -0.0242 |
| [S64] at 20k, 1,024 | -0.0027 / -0.0011 | +0.0013 / +0.0020 | -0.0055 / -0.0027 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64+Lrep]: 10k 0.9989 / 0.6885, 40k 0.9042 / 0.6126, 80k 0.8896 / 0.6052.
