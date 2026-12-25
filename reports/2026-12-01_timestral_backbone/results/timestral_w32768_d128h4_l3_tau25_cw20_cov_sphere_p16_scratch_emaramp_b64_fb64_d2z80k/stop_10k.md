**10k stop** of `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: the tuned kernel of head size 32).

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 10k | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | blue with the sphere (width 256, 6 + 6 layers) at 10k |
|---|---|---|---|
| 32,768 | 0.9644 / 0.6579 | 0.9332 / 0.6352 | 0.8299 / 0.5770 |
| 8,192 | 0.9517 / 0.6491 | 0.9251 / 0.6311 | 0.8299 / 0.5765 |
| 1,024 | 0.9867 / 0.6768 | 0.9598 / 0.6498 | 0.9117 / 0.6300 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-MASE | 0.9644 | 0.9332 | +0.0312 | worse |
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-CRPS | 0.6579 | 0.6352 | +0.0227 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 0.9644 | 0.8299 | +0.1345 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.6579 | 0.5770 | +0.0809 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-MASE | 0.9517 | 0.9251 | +0.0266 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-CRPS | 0.6491 | 0.6311 | +0.0180 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 0.9517 | 0.8299 | +0.1218 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.6491 | 0.5765 | +0.0726 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-MASE | 0.9867 | 0.9598 | +0.0269 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k | GM-CRPS | 0.6768 | 0.6498 | +0.0270 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-MASE | 0.9867 | 0.9117 | +0.0750 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 10k | GM-CRPS | 0.6768 | 0.6300 | +0.0468 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.9652 / 0.7060 | 0.9577 / 0.6112 | 0.9689 / 0.5885 |
| This run at 10k, 8,192 | 0.9528 / 0.6972 | 0.9460 / 0.6053 | 0.9545 / 0.5774 |
| This run at 10k, 1,024 | 0.9603 / 0.7068 | 1.0112 / 0.6509 | 1.0335 / 0.6281 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k, 32,768 | 0.9171 / 0.6669 | 0.9418 / 0.5985 | 0.9675 / 0.5935 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k, 8,192 | 0.9094 / 0.6625 | 0.9330 / 0.5940 | 0.9593 / 0.5906 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 10k, 1,024 | 0.9195 / 0.6685 | 1.0169 / 0.6447 | 1.0134 / 0.6083 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere (width 256, 6 + 6 layers) at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 80k 0.8941 / 0.6072.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
