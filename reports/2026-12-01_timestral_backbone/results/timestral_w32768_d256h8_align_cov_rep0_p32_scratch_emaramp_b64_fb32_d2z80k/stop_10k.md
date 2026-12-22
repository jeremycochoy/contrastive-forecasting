**10k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), forecast blocks of 1 to 32 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of the dark purple run `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch 32 --forecast-block 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the 3 runs of ours, the Timestral decode (score.py of e2c14843, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 10k | the dark purple run (patch 16, blocks of up to 1,024 values) at 10k | the patch-32 width-256 run (blocks of up to 4,096 values) at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|---|
| 32,768 | 0.8725 / 0.5934 | 0.8472 / 0.5968 | 0.9348 / 0.6399 | n/a | n/a |
| 8,192 | 0.8769 / 0.5973 | 0.8493 / 0.5965 | 0.9365 / 0.6397 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 0.9229 / 0.6308 | 0.9195 / 0.6437 | 0.9963 / 0.6904 | n/a | n/a |

This run minus the reference at the same context (32,768 and 8,192). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 10k | GM-MASE | 0.8725 | 0.8472 | +0.0253 | worse |
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 10k | GM-CRPS | 0.5934 | 0.5968 | -0.0034 | within noise |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 10k | GM-MASE | 0.8725 | 0.9348 | -0.0623 | better |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 10k | GM-CRPS | 0.5934 | 0.6399 | -0.0465 | better |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 10k | GM-MASE | 0.8769 | 0.8493 | +0.0276 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 10k | GM-CRPS | 0.5973 | 0.5965 | +0.0008 | within noise |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 10k | GM-MASE | 0.8769 | 0.9365 | -0.0596 | better |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 10k | GM-CRPS | 0.5973 | 0.6397 | -0.0424 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8769 | 0.8626 | +0.0143 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5973 | 0.5904 | +0.0069 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8769 | 0.8493 | +0.0276 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5973 | 0.5778 | +0.0195 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8715 / 0.6412 | 0.8724 / 0.5484 | 0.8750 / 0.5243 |
| This run at 10k, 8,192 | 0.8728 / 0.6431 | 0.8775 / 0.5525 | 0.8870 / 0.5320 |
| This run at 10k, 1,024 | 0.8885 / 0.6527 | 0.9518 / 0.6082 | 0.9885 / 0.5982 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 10k, 32,768 | 0.9577 / 0.7135 | 0.9046 / 0.5652 | 0.9067 / 0.5449 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 10k, 8,192 | 0.9526 / 0.7114 | 0.9140 / 0.5661 | 0.9179 / 0.5473 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 10k, 1,024 | 0.9811 / 0.7287 | 1.0018 / 0.6509 | 1.0318 / 0.6358 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
