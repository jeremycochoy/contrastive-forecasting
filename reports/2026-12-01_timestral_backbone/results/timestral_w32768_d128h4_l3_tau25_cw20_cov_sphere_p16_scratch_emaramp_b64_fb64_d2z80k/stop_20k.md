**20k stop** of `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: the tuned kernel of head size 32).

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 20k | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | blue with the sphere (width 256, 6 + 6 layers) at 20k |
|---|---|---|---|
| 32,768 | 0.9366 / 0.6426 | 0.8752 / 0.5851 | 0.7925 / 0.5469 |
| 8,192 | 0.9287 / 0.6387 | 0.8719 / 0.5827 | 0.7976 / 0.5494 |
| 1,024 | 0.9557 / 0.6587 | 0.9346 / 0.6329 | 0.8851 / 0.6006 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-MASE | 0.9366 | 0.8752 | +0.0614 | worse |
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-CRPS | 0.6426 | 0.5851 | +0.0575 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 0.9366 | 0.7925 | +0.1441 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6426 | 0.5469 | +0.0957 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-MASE | 0.9287 | 0.8719 | +0.0568 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-CRPS | 0.6387 | 0.5827 | +0.0560 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 0.9287 | 0.7976 | +0.1311 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6387 | 0.5494 | +0.0893 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-MASE | 0.9557 | 0.9346 | +0.0211 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k | GM-CRPS | 0.6587 | 0.6329 | +0.0258 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-MASE | 0.9557 | 0.8851 | +0.0706 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 20k | GM-CRPS | 0.6587 | 0.6006 | +0.0581 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.9318 / 0.6924 | 0.9400 / 0.5958 | 0.9460 / 0.5702 |
| This run at 20k, 8,192 | 0.9230 / 0.6868 | 0.9300 / 0.5914 | 0.9425 / 0.5701 |
| This run at 20k, 1,024 | 0.9302 / 0.6927 | 0.9864 / 0.6338 | 0.9942 / 0.6001 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k, 32,768 | 0.8678 / 0.6259 | 0.8796 / 0.5424 | 0.8905 / 0.5290 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k, 8,192 | 0.8647 / 0.6239 | 0.8739 / 0.5383 | 0.8889 / 0.5273 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 20k, 1,024 | 0.8879 / 0.6437 | 0.9915 / 0.6301 | 1.0075 / 0.6080 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere (width 256, 6 + 6 layers) at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.9644 / 0.6579, 40k 0.9101 / 0.6163, 80k 0.8941 / 0.6072.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
