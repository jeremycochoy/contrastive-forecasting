**80k stop** of `timestral_w32768_d64h4_l3_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`. [S64+Lrep] = the FLAGS of [S64] with `--rep-weight 1 --rep-positive constant`. L_rep has the weight 1. Its positive is the cosine 1 with no gradient, thus L_rep pushes the negatives only. Width 64 (4 heads of 16), 369,611 parameters, 3 encoder and 3 forecaster layers, window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, code 4f5f4dc7. The trainer ran on cf-528e GPU 1 (the local copy of GiftEvalPretrain). The head and the scores ran on cf-528f, the head on the local copy (`--data-root /workspace/gift`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs, with train_head.py and score.py of 4f5f4dc7 (D2Z 15k) for [S64+Lrep], and of f2c21236 for [S64].

| Context | [S64+Lrep] at 80k | [S64] (L_rep weight 0) at 80k |
|---|---|---|
| 32,768 | 0.8896 / 0.6052 | 0.8909 / 0.6024 |
| 8,192 | 0.8849 / 0.6006 | 0.8910 / 0.6014 |
| 1,024 | 0.9549 / 0.6572 | 0.9523 / 0.6504 |

[S64+Lrep] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] at 80k | GM-MASE | 0.8896 | 0.8909 | -0.0013 | within noise |
| 32,768 | [S64] at 80k | GM-CRPS | 0.6052 | 0.6024 | +0.0028 | within noise |
| 8,192 | [S64] at 80k | GM-MASE | 0.8849 | 0.8910 | -0.0061 | within noise |
| 8,192 | [S64] at 80k | GM-CRPS | 0.6006 | 0.6014 | -0.0008 | within noise |
| 1,024 | [S64] at 80k | GM-MASE | 0.9549 | 0.9523 | +0.0026 | within noise |
| 1,024 | [S64] at 80k | GM-CRPS | 0.6572 | 0.6504 | +0.0068 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S64+Lrep] at 80k, 32,768 | 0.9009 / 0.6597 | 0.8651 / 0.5474 | 0.8853 / 0.5338 |
| [S64+Lrep] at 80k, 8,192 | 0.8928 / 0.6543 | 0.8627 / 0.5422 | 0.8870 / 0.5315 |
| [S64+Lrep] at 80k, 1,024 | 0.9194 / 0.6809 | 0.9963 / 0.6413 | 1.0105 / 0.6140 |
| [S64] at 80k, 32,768 | 0.8981 / 0.6553 | 0.8762 / 0.5477 | 0.8868 / 0.5314 |
| [S64] at 80k, 8,192 | 0.8920 / 0.6519 | 0.8816 / 0.5478 | 0.8981 / 0.5346 |
| [S64] at 80k, 1,024 | 0.9136 / 0.6745 | 1.0010 / 0.6334 | 1.0100 / 0.6072 |

[S64+Lrep] minus the reference in each term (GM-MASE / GM-CRPS):

| Reference and context | short | medium | long |
|---|---|---|---|
| [S64] at 80k, 32,768 | +0.0028 / +0.0044 | -0.0111 / -0.0003 | -0.0015 / +0.0024 |
| [S64] at 80k, 8,192 | +0.0008 / +0.0024 | -0.0189 / -0.0056 | -0.0111 / -0.0031 |
| [S64] at 80k, 1,024 | +0.0058 / +0.0064 | -0.0047 / +0.0079 | +0.0005 / +0.0068 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S64+Lrep]: 10k 0.9989 / 0.6885, 20k 0.9344 / 0.6386, 40k 0.9042 / 0.6126.
