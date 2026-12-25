**80k stop** of `timestral_w32768_d64h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC64] = blue with the sphere at width 64 (4 heads of 16) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with the size flags of [S64] and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 80k | [S64] (the same size, L_align) at 80k | blue with the sphere (width 256, 6 + 6 layers) at 80k |
|---|---|---|---|
| 32,768 | 0.9269 / 0.6316 | 0.8909 / 0.6024 | 0.7728 / 0.5368 |
| 8,192 | 0.9210 / 0.6255 | 0.8910 / 0.6014 | 0.7793 / 0.5419 |
| 1,024 | 0.9590 / 0.6516 | 0.9523 / 0.6504 | 0.8579 / 0.5916 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S64] (the same size, L_align) at 80k | GM-MASE | 0.9269 | 0.8909 | +0.0360 | worse |
| 32,768 | [S64] (the same size, L_align) at 80k | GM-CRPS | 0.6316 | 0.6024 | +0.0292 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.9269 | 0.7728 | +0.1541 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6316 | 0.5368 | +0.0948 | worse |
| 8,192 | [S64] (the same size, L_align) at 80k | GM-MASE | 0.9210 | 0.8910 | +0.0300 | worse |
| 8,192 | [S64] (the same size, L_align) at 80k | GM-CRPS | 0.6255 | 0.6014 | +0.0241 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.9210 | 0.7793 | +0.1417 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6255 | 0.5419 | +0.0836 | worse |
| 1,024 | [S64] (the same size, L_align) at 80k | GM-MASE | 0.9590 | 0.9523 | +0.0067 | within noise |
| 1,024 | [S64] (the same size, L_align) at 80k | GM-CRPS | 0.6516 | 0.6504 | +0.0012 | within noise |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.9590 | 0.8579 | +0.1011 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6516 | 0.5916 | +0.0600 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.9227 / 0.6706 | 0.9303 / 0.5983 | 0.9347 / 0.5700 |
| This run at 80k, 8,192 | 0.9136 / 0.6651 | 0.9268 / 0.5901 | 0.9348 / 0.5643 |
| This run at 80k, 1,024 | 0.9278 / 0.6781 | 1.0007 / 0.6359 | 1.0022 / 0.6017 |
| [S64] (the same size, L_align) at 80k, 32,768 | 0.8981 / 0.6553 | 0.8762 / 0.5477 | 0.8868 / 0.5314 |
| [S64] (the same size, L_align) at 80k, 8,192 | 0.8920 / 0.6519 | 0.8816 / 0.5478 | 0.8981 / 0.5346 |
| [S64] (the same size, L_align) at 80k, 1,024 | 0.9136 / 0.6745 | 1.0010 / 0.6334 | 1.0100 / 0.6072 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
