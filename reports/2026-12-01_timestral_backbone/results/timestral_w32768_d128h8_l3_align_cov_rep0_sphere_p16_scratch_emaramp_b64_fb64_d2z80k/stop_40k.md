**40k stop** of `timestral_w32768_d128h8_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S128] = the recipe of run C at width 128 (8 heads of 16), 3 encoder and 3 forecaster layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere (the context latents that the forecaster reads and its output f at the norm sqrt(128) = 11.31, after SIGReg; e and the query tokens not on the sphere); the trainer on cf-513au GPU 0 (the local copy); the head and the scores on cf-513au, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode for all runs; [S128] and [S64] with train_head.py and score.py of f2c21236 (D2Z 15k); run C with score.py of e2c14843. n/a: no score of this run at this step yet.

| Context | [S128] at 40k | run C (width 256, 8 heads of 32, 6 + 6 layers, no sphere) at 40k | [S64] at 40k |
|---|---|---|---|
| 32,768 | 0.8615 / 0.5809 | 0.7988 / 0.5645 | 0.8899 / 0.6049 |
| 8,192 | 0.8575 / 0.5774 | 0.8052 / 0.5694 | 0.8888 / 0.6037 |
| 1,024 | 0.9025 / 0.6185 | 0.8643 / 0.6060 | 0.9584 / 0.6574 |

[S128] minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C at 40k | GM-MASE | 0.8615 | 0.7988 | +0.0627 | worse |
| 32,768 | run C at 40k | GM-CRPS | 0.5809 | 0.5645 | +0.0164 | worse |
| 32,768 | [S64] at 40k | GM-MASE | 0.8615 | 0.8899 | -0.0284 | better |
| 32,768 | [S64] at 40k | GM-CRPS | 0.5809 | 0.6049 | -0.0240 | better |
| 8,192 | run C at 40k | GM-MASE | 0.8575 | 0.8052 | +0.0523 | worse |
| 8,192 | run C at 40k | GM-CRPS | 0.5774 | 0.5694 | +0.0080 | within noise |
| 8,192 | [S64] at 40k | GM-MASE | 0.8575 | 0.8888 | -0.0313 | better |
| 8,192 | [S64] at 40k | GM-CRPS | 0.5774 | 0.6037 | -0.0263 | better |
| 1,024 | run C at 40k | GM-MASE | 0.9025 | 0.8643 | +0.0382 | worse |
| 1,024 | run C at 40k | GM-CRPS | 0.6185 | 0.6060 | +0.0125 | worse |
| 1,024 | [S64] at 40k | GM-MASE | 0.9025 | 0.9584 | -0.0559 | better |
| 1,024 | [S64] at 40k | GM-CRPS | 0.6185 | 0.6574 | -0.0389 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [S128] at 40k, 32,768 | 0.8536 / 0.6234 | 0.8626 / 0.5345 | 0.8815 / 0.5247 |
| [S128] at 40k, 8,192 | 0.8501 / 0.6208 | 0.8563 / 0.5292 | 0.8784 / 0.5211 |
| [S128] at 40k, 1,024 | 0.8671 / 0.6370 | 0.9455 / 0.6046 | 0.9567 / 0.5857 |
| run C at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| run C at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| run C at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| [S64] at 40k, 32,768 | 0.9039 / 0.6624 | 0.8650 / 0.5450 | 0.8785 / 0.5291 |
| [S64] at 40k, 8,192 | 0.8972 / 0.6581 | 0.8672 / 0.5453 | 0.8890 / 0.5330 |
| [S64] at 40k, 1,024 | 0.9214 / 0.6796 | 1.0081 / 0.6436 | 1.0100 / 0.6158 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [S128]: 10k 0.9332 / 0.6352, 20k 0.8752 / 0.5851, 60k 0.8545 / 0.5802, 80k 0.8443 / 0.5784.
