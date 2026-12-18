**10k stop** of `timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 8 encoder and 8 forecaster layers, patch 16, width 192, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of red `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | red (window 8,192) at 10k | run A (patch 16) at 10k | run C (w256, p16, block 64) at 10k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8824 / 0.5920 | n/a | n/a | n/a | 0.9221 / 0.6301 | 0.8472 / 0.5968 |
| 8,192 | 0.8803 / 0.5905 | 0.8626 / 0.5904 | 0.8493 / 0.5778 | 0.8300 / 0.5810 | 0.9220 / 0.6297 | 0.8493 / 0.5965 |
| 1,024 | 0.9313 / 0.6323 | n/a | n/a | 0.8694 / 0.6097 | 1.0188 / 0.7031 | 0.9195 / 0.6437 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run A (patch 16) at 10k | GM-MASE | 0.8824 | 0.9221 | -0.0397 | better |
| 32,768 | run A (patch 16) at 10k | GM-CRPS | 0.5920 | 0.6301 | -0.0381 | better |
| 32,768 | run C (w256, p16, block 64) at 10k | GM-MASE | 0.8824 | 0.8472 | +0.0352 | worse |
| 32,768 | run C (w256, p16, block 64) at 10k | GM-CRPS | 0.5920 | 0.5968 | -0.0048 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8803 | 0.8626 | +0.0177 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5905 | 0.5904 | +0.0001 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8803 | 0.8493 | +0.0310 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5905 | 0.5778 | +0.0127 | worse |
| 8,192 | red (window 8,192) at 10k | GM-MASE | 0.8803 | 0.8300 | +0.0503 | worse |
| 8,192 | red (window 8,192) at 10k | GM-CRPS | 0.5905 | 0.5810 | +0.0095 | within noise |
| 8,192 | run A (patch 16) at 10k | GM-MASE | 0.8803 | 0.9220 | -0.0417 | better |
| 8,192 | run A (patch 16) at 10k | GM-CRPS | 0.5905 | 0.6297 | -0.0392 | better |
| 8,192 | run C (w256, p16, block 64) at 10k | GM-MASE | 0.8803 | 0.8493 | +0.0310 | worse |
| 8,192 | run C (w256, p16, block 64) at 10k | GM-CRPS | 0.5905 | 0.5965 | -0.0060 | within noise |
| 1,024 | red (window 8,192) at 10k | GM-MASE | 0.9313 | 0.8694 | +0.0619 | worse |
| 1,024 | red (window 8,192) at 10k | GM-CRPS | 0.6323 | 0.6097 | +0.0226 | worse |
| 1,024 | run A (patch 16) at 10k | GM-MASE | 0.9313 | 1.0188 | -0.0875 | better |
| 1,024 | run A (patch 16) at 10k | GM-CRPS | 0.6323 | 0.7031 | -0.0708 | better |
| 1,024 | run C (w256, p16, block 64) at 10k | GM-MASE | 0.9313 | 0.9195 | +0.0118 | within noise |
| 1,024 | run C (w256, p16, block 64) at 10k | GM-CRPS | 0.6323 | 0.6437 | -0.0114 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8859 / 0.6397 | 0.8730 / 0.5422 | 0.8826 / 0.5278 |
| This run at 10k, 8,192 | 0.8819 / 0.6381 | 0.8728 / 0.5407 | 0.8837 / 0.5265 |
| This run at 10k, 1,024 | 0.8976 / 0.6498 | 0.9591 / 0.6104 | 0.9962 / 0.6096 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| red (window 8,192) at 10k, 8,192 | 0.8252 / 0.6339 | 0.8222 / 0.5229 | 0.8506 / 0.5140 |
| red (window 8,192) at 10k, 1,024 | 0.8345 / 0.6416 | 0.9098 / 0.5807 | 0.9251 / 0.5600 |
| run A (patch 16) at 10k, 32,768 | 0.9658 / 0.7150 | 0.8665 / 0.5427 | 0.8690 / 0.5252 |
| run A (patch 16) at 10k, 8,192 | 0.9596 / 0.7104 | 0.8695 / 0.5441 | 0.8808 / 0.5316 |
| run A (patch 16) at 10k, 1,024 | 1.0005 / 0.7403 | 1.0419 / 0.6729 | 1.0447 / 0.6417 |
| run C (w256, p16, block 64) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| run C (w256, p16, block 64) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| run C (w256, p16, block 64) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
