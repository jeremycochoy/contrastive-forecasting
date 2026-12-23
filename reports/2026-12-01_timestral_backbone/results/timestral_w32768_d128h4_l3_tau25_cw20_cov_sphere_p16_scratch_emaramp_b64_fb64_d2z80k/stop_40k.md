**40k stop** of `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: the tuned kernel of head size 32).

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 40k | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | blue with the sphere (width 256, 6 + 6 layers) at 40k |
|---|---|---|---|
| 32,768 | 0.9101 / 0.6163 | 0.8615 / 0.5809 | 0.7766 / 0.5417 |
| 8,192 | 0.9029 / 0.6133 | 0.8575 / 0.5774 | 0.7833 / 0.5465 |
| 1,024 | 0.9344 / 0.6388 | 0.9025 / 0.6185 | 0.8619 / 0.5924 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-MASE | 0.9101 | 0.8615 | +0.0486 | worse |
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-CRPS | 0.6163 | 0.5809 | +0.0354 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9101 | 0.7766 | +0.1335 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6163 | 0.5417 | +0.0746 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-MASE | 0.9029 | 0.8575 | +0.0454 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-CRPS | 0.6133 | 0.5774 | +0.0359 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9029 | 0.7833 | +0.1196 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6133 | 0.5465 | +0.0668 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-MASE | 0.9344 | 0.9025 | +0.0319 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k | GM-CRPS | 0.6388 | 0.6185 | +0.0203 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-MASE | 0.9344 | 0.8619 | +0.0725 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 40k | GM-CRPS | 0.6388 | 0.5924 | +0.0464 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9112 / 0.6629 | 0.9081 / 0.5738 | 0.9093 / 0.5470 |
| This run at 40k, 8,192 | 0.9017 / 0.6584 | 0.9020 / 0.5714 | 0.9069 / 0.5468 |
| This run at 40k, 1,024 | 0.8992 / 0.6585 | 0.9761 / 0.6236 | 0.9889 / 0.6041 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k, 32,768 | 0.8536 / 0.6234 | 0.8626 / 0.5345 | 0.8815 / 0.5247 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k, 8,192 | 0.8501 / 0.6208 | 0.8563 / 0.5292 | 0.8784 / 0.5211 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 40k, 1,024 | 0.8671 / 0.6370 | 0.9455 / 0.6046 | 0.9567 / 0.5857 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 32,768 | 0.7923 / 0.5904 | 0.7491 / 0.4898 | 0.7638 / 0.4780 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 8,192 | 0.7909 / 0.5902 | 0.7611 / 0.4968 | 0.7861 / 0.4915 |
| blue with the sphere (width 256, 6 + 6 layers) at 40k, 1,024 | 0.8196 / 0.6096 | 0.9179 / 0.5829 | 0.9233 / 0.5587 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.9644 / 0.6579, 20k 0.9366 / 0.6426, 80k 0.8941 / 0.6072.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
