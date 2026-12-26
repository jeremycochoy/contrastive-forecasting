**60k stop** of `timestral_w32768_d128h4_l3_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([SC128b] = blue with the sphere at width 128 (4 heads of 32) and 3 + 3 layers: window 32,768, batch 64, patch 16, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, the latent sphere, and the loss of blue (contrastive, tau 2.5, contrastive weight 20, SIGReg 0.025 on e and 0.25 on h). The flags of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--width 128 --heads 4 --encoder-layers 3 --forecaster-layers 3` and the Hub stream. The trainer, the head and the scores on cf-513aw). 97 configs, GM-MASE / GM-CRPS. Lower is better.

[SC128b] differs from [S128] also in the heads: 4 heads of 32 against 8 heads of 16 (the user, 12:1x UTC: the tuned kernel of head size 32).

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the references. n/a: no score at this step.

| Context | This run at 60k | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | blue with the sphere (width 256, 6 + 6 layers) at 60k |
|---|---|---|---|
| 32,768 | 0.9036 / 0.6150 | 0.8545 / 0.5802 | 0.7711 / 0.5341 |
| 8,192 | 0.8963 / 0.6123 | 0.8517 / 0.5787 | 0.7764 / 0.5382 |
| 1,024 | 0.9288 / 0.6383 | 0.8988 / 0.6156 | 0.8626 / 0.5895 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-MASE | 0.9036 | 0.8545 | +0.0491 | worse |
| 32,768 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-CRPS | 0.6150 | 0.5802 | +0.0348 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.9036 | 0.7711 | +0.1325 | worse |
| 32,768 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6150 | 0.5341 | +0.0809 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-MASE | 0.8963 | 0.8517 | +0.0446 | worse |
| 8,192 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-CRPS | 0.6123 | 0.5787 | +0.0336 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.8963 | 0.7764 | +0.1199 | worse |
| 8,192 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6123 | 0.5382 | +0.0741 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-MASE | 0.9288 | 0.8988 | +0.0300 | worse |
| 1,024 | [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k | GM-CRPS | 0.6383 | 0.6156 | +0.0227 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-MASE | 0.9288 | 0.8626 | +0.0662 | worse |
| 1,024 | blue with the sphere (width 256, 6 + 6 layers) at 60k | GM-CRPS | 0.6383 | 0.5895 | +0.0488 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.9034 / 0.6618 | 0.9026 / 0.5709 | 0.9052 / 0.5467 |
| This run at 60k, 8,192 | 0.8925 / 0.6564 | 0.8977 / 0.5702 | 0.9051 / 0.5481 |
| This run at 60k, 1,024 | 0.8936 / 0.6595 | 0.9663 / 0.6201 | 0.9877 / 0.6031 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k, 32,768 | 0.8517 / 0.6273 | 0.8493 / 0.5301 | 0.8673 / 0.5179 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k, 8,192 | 0.8478 / 0.6256 | 0.8464 / 0.5271 | 0.8671 / 0.5178 |
| [S128] (width 128, 3 + 3 layers, L_align, 8 heads of 16) at 60k, 1,024 | 0.8629 / 0.6397 | 0.9390 / 0.5961 | 0.9574 / 0.5751 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 32,768 | 0.7869 / 0.5818 | 0.7468 / 0.4860 | 0.7548 / 0.4691 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 8,192 | 0.7857 / 0.5816 | 0.7552 / 0.4913 | 0.7737 / 0.4810 |
| blue with the sphere (width 256, 6 + 6 layers) at 60k, 1,024 | 0.8163 / 0.6034 | 0.9224 / 0.5840 | 0.9319 / 0.5600 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.9644 / 0.6579, 20k 0.9366 / 0.6426, 40k 0.9101 / 0.6163, 80k 0.8941 / 0.6072.

The head (train_head.py of f2c21236, D2Z 15k, the local copy of GiftEvalPretrain) and the 3 scores of this stop ran on cf-513ax (the shared queue of the ablation boxes), not on cf-513aw.
