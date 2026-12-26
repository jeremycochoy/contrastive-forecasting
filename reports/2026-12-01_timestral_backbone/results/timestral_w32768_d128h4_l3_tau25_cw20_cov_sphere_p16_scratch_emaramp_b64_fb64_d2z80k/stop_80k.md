**80k stop** of `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: the tuned kernel of head size 32).

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 80k | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | blue with the sphere (width 256, 6 + 6 layers) at 80k |
|---|---|---|---|
| 32,768 | 0.8941 / 0.6072 | 0.8443 / 0.5784 | 0.7728 / 0.5368 |
| 8,192 | 0.8871 / 0.6038 | 0.8409 / 0.5763 | 0.7793 / 0.5419 |
| 1,024 | 0.9234 / 0.6342 | 0.8928 / 0.6135 | 0.8579 / 0.5916 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-MASE | 0.8941 | 0.8443 | +0.0498 | worse |
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-CRPS | 0.6072 | 0.5784 | +0.0288 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.8941 | 0.7728 | +0.1213 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6072 | 0.5368 | +0.0704 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-MASE | 0.8871 | 0.8409 | +0.0462 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-CRPS | 0.6038 | 0.5763 | +0.0275 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.8871 | 0.7793 | +0.1078 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6038 | 0.5419 | +0.0619 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-MASE | 0.9234 | 0.8928 | +0.0306 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k | GM-CRPS | 0.6342 | 0.6135 | +0.0207 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-MASE | 0.9234 | 0.8579 | +0.0655 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 80k | GM-CRPS | 0.6342 | 0.5916 | +0.0426 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8937 / 0.6545 | 0.8942 / 0.5622 | 0.8950 / 0.5387 |
| This run at 80k, 8,192 | 0.8850 / 0.6502 | 0.8878 / 0.5595 | 0.8919 / 0.5369 |
| This run at 80k, 1,024 | 0.8864 / 0.6544 | 0.9668 / 0.6180 | 0.9816 / 0.5996 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k, 32,768 | 0.8425 / 0.6266 | 0.8362 / 0.5264 | 0.8574 / 0.5155 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k, 8,192 | 0.8381 / 0.6243 | 0.8315 / 0.5231 | 0.8577 / 0.5150 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 80k, 1,024 | 0.8539 / 0.6397 | 0.9376 / 0.5917 | 0.9554 / 0.5701 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere (width 256, 6 + 6 layers) at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
