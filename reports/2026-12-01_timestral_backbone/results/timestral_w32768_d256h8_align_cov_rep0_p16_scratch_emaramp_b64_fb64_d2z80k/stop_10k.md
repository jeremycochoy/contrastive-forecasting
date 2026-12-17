**10k stop** of `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16 --width 256 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | run 1 (patch 32, width 192) at 10k | run A (patch 16) at 10k | run B (width 256) at 10k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8472 / 0.5968 | n/a | n/a | 0.9604 / 0.6723 | 0.9221 / 0.6301 | 0.9348 / 0.6399 |
| 8,192 | 0.8493 / 0.5965 | 0.8626 / 0.5904 | 0.8493 / 0.5778 | 0.9528 / 0.6670 | 0.9220 / 0.6297 | 0.9365 / 0.6397 |
| 1,024 | 0.9195 / 0.6437 | n/a | n/a | 0.9972 / 0.7059 | 1.0188 / 0.7031 | 0.9963 / 0.6904 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 10k | GM-MASE | 0.8472 | 0.9604 | -0.1132 | better |
| 32,768 | run 1 (patch 32, width 192) at 10k | GM-CRPS | 0.5968 | 0.6723 | -0.0755 | better |
| 32,768 | run A (patch 16) at 10k | GM-MASE | 0.8472 | 0.9221 | -0.0749 | better |
| 32,768 | run A (patch 16) at 10k | GM-CRPS | 0.5968 | 0.6301 | -0.0333 | better |
| 32,768 | run B (width 256) at 10k | GM-MASE | 0.8472 | 0.9348 | -0.0876 | better |
| 32,768 | run B (width 256) at 10k | GM-CRPS | 0.5968 | 0.6399 | -0.0431 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8493 | 0.8626 | -0.0133 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5965 | 0.5904 | +0.0061 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8493 | 0.8493 | +0.0000 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5965 | 0.5778 | +0.0187 | worse |
| 8,192 | run 1 (patch 32, width 192) at 10k | GM-MASE | 0.8493 | 0.9528 | -0.1035 | better |
| 8,192 | run 1 (patch 32, width 192) at 10k | GM-CRPS | 0.5965 | 0.6670 | -0.0705 | better |
| 8,192 | run A (patch 16) at 10k | GM-MASE | 0.8493 | 0.9220 | -0.0727 | better |
| 8,192 | run A (patch 16) at 10k | GM-CRPS | 0.5965 | 0.6297 | -0.0332 | better |
| 8,192 | run B (width 256) at 10k | GM-MASE | 0.8493 | 0.9365 | -0.0872 | better |
| 8,192 | run B (width 256) at 10k | GM-CRPS | 0.5965 | 0.6397 | -0.0432 | better |
| 1,024 | run 1 (patch 32, width 192) at 10k | GM-MASE | 0.9195 | 0.9972 | -0.0777 | better |
| 1,024 | run 1 (patch 32, width 192) at 10k | GM-CRPS | 0.6437 | 0.7059 | -0.0622 | better |
| 1,024 | run A (patch 16) at 10k | GM-MASE | 0.9195 | 1.0188 | -0.0993 | better |
| 1,024 | run A (patch 16) at 10k | GM-CRPS | 0.6437 | 0.7031 | -0.0594 | better |
| 1,024 | run B (width 256) at 10k | GM-MASE | 0.9195 | 0.9963 | -0.0768 | better |
| 1,024 | run B (width 256) at 10k | GM-CRPS | 0.6437 | 0.6904 | -0.0467 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| This run at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| This run at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| run 1 (patch 32, width 192) at 10k, 32,768 | 0.9797 / 0.7596 | 0.9443 / 0.5888 | 0.9273 / 0.5574 |
| run 1 (patch 32, width 192) at 10k, 8,192 | 0.9726 / 0.7545 | 0.9303 / 0.5797 | 0.9246 / 0.5558 |
| run 1 (patch 32, width 192) at 10k, 1,024 | 0.9842 / 0.7672 | 1.0077 / 0.6500 | 1.0212 / 0.6164 |
| run A (patch 16) at 10k, 32,768 | 0.9658 / 0.7150 | 0.8665 / 0.5427 | 0.8690 / 0.5252 |
| run A (patch 16) at 10k, 8,192 | 0.9596 / 0.7104 | 0.8695 / 0.5441 | 0.8808 / 0.5316 |
| run A (patch 16) at 10k, 1,024 | 1.0005 / 0.7403 | 1.0419 / 0.6729 | 1.0447 / 0.6417 |
| run B (width 256) at 10k, 32,768 | 0.9577 / 0.7135 | 0.9046 / 0.5652 | 0.9067 / 0.5449 |
| run B (width 256) at 10k, 8,192 | 0.9526 / 0.7114 | 0.9140 / 0.5661 | 0.9179 / 0.5473 |
| run B (width 256) at 10k, 1,024 | 0.9811 / 0.7287 | 1.0018 / 0.6509 | 1.0318 / 0.6358 |
