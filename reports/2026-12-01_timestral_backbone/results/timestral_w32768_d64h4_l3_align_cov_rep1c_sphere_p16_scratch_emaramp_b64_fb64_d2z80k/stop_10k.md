**10k stop** of `timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64+Lrep] = the FLAGS of [S64] with `--rep-weight 1 --rep-positive constant`. L_rep has the weight 1. Its positive is the cosine 1 with no gradient, thus L_rep pushes the negatives only. Width 64 (4 heads of 16), 369,611 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 1 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528e, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64+Lrep], and of f2c21236 for [S64].

| Context | [S64+Lrep] at 10k | [S64] (L_rep weight 0) at 10k |
|---|---|---|
| 32,768 | 0.9989 / 0.6885 | 1.0282 / 0.7015 |
| 8,192 | 0.9814 / 0.6778 | 1.0088 / 0.6865 |
| 1,024 | 1.0114 / 0.6924 | 1.0098 / 0.6917 |

[S64+Lrep] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] at 10k | GM-MASE | 0.9989 | 1.0282 | -0.0293 | better |
| 32,768 | [S64] at 10k | GM-CRPS | 0.6885 | 0.7015 | -0.0130 | better |
| 8,192 | [S64] at 10k | GM-MASE | 0.9814 | 1.0088 | -0.0274 | better |
| 8,192 | [S64] at 10k | GM-CRPS | 0.6778 | 0.6865 | -0.0087 | within noise |
| 1,024 | [S64] at 10k | GM-MASE | 1.0114 | 1.0098 | +0.0016 | within noise |
| 1,024 | [S64] at 10k | GM-CRPS | 0.6924 | 0.6917 | +0.0007 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64+Lrep] at 10k, 32,768 | 0.9929 / 0.7333 | 1.0051 / 0.6454 | 1.0086 / 0.6227 |
| [S64+Lrep] at 10k, 8,192 | 0.9786 / 0.7234 | 0.9794 / 0.6320 | 0.9907 / 0.6129 |
| [S64+Lrep] at 10k, 1,024 | 0.9777 / 0.7175 | 1.0569 / 0.6824 | 1.0577 / 0.6401 |
| [S64] at 10k, 32,768 | 0.9963 / 0.7336 | 1.0676 / 0.6726 | 1.0754 / 0.6507 |
| [S64] at 10k, 8,192 | 0.9806 / 0.7215 | 1.0381 / 0.6522 | 1.0557 / 0.6343 |
| [S64] at 10k, 1,024 | 0.9766 / 0.7157 | 1.0540 / 0.6794 | 1.0558 / 0.6441 |

[S64+Lrep] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S64] at 10k, 32,768 | -0.0034 / -0.0003 | -0.0625 / -0.0272 | -0.0668 / -0.0280 |
| [S64] at 10k, 8,192 | -0.0020 / +0.0019 | -0.0587 / -0.0202 | -0.0650 / -0.0214 |
| [S64] at 10k, 1,024 | +0.0011 / +0.0018 | +0.0029 / +0.0030 | +0.0019 / -0.0040 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64+Lrep]: 20k 0.9344 / 0.6386, 40k 0.9042 / 0.6126, 80k 0.8896 / 0.6052.
