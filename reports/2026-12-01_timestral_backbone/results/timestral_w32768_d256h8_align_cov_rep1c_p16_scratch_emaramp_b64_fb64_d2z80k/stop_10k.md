**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the flags of run C `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 (the Hub stream), the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream of [C] + L_rep drew 33 chunks again between steps 10,400 and 10,600 (after the 10k save). Thus its chunk order differs from run C from there. The data mix and the flags stay the same.

The decodes: our runs, the Timestral decode (score.py of e2c14843; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 10k | run C (no L_rep) at 10k | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|---|
| 32,768 | 0.8372 / 0.5768 | 0.8472 / 0.5968 | 0.8824 / 0.5920 | 0.8600 / 0.5892 | n/a |
| 8,192 | 0.8364 / 0.5766 | 0.8493 / 0.5965 | 0.8803 / 0.5905 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 0.9058 / 0.6168 | 0.9195 / 0.6437 | 0.9313 / 0.6323 | 0.9555 / 0.6492 | 0.9229 / 0.6285 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 10k | GM-MASE | 0.8372 | 0.8472 | -0.0100 | within noise |
| 32,768 | run C (no L_rep) at 10k | GM-CRPS | 0.5768 | 0.5968 | -0.0200 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-MASE | 0.8372 | 0.8824 | -0.0452 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-CRPS | 0.5768 | 0.5920 | -0.0152 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8372 | 0.8600 | -0.0228 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5768 | 0.5892 | -0.0124 | better |
| 8,192 | run C (no L_rep) at 10k | GM-MASE | 0.8364 | 0.8493 | -0.0129 | within noise |
| 8,192 | run C (no L_rep) at 10k | GM-CRPS | 0.5766 | 0.5965 | -0.0199 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-MASE | 0.8364 | 0.8803 | -0.0439 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-CRPS | 0.5766 | 0.5905 | -0.0139 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8364 | 0.8626 | -0.0262 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5766 | 0.5904 | -0.0138 | better |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8364 | 0.8493 | -0.0129 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5766 | 0.5778 | -0.0012 | within noise |
| 1,024 | run C (no L_rep) at 10k | GM-MASE | 0.9058 | 0.9195 | -0.0137 | within noise |
| 1,024 | run C (no L_rep) at 10k | GM-CRPS | 0.6168 | 0.6437 | -0.0269 | better |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-MASE | 0.9058 | 0.9313 | -0.0255 | better |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 10k | GM-CRPS | 0.6168 | 0.6323 | -0.0155 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.9058 | 0.9555 | -0.0497 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6168 | 0.6492 | -0.0324 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.9058 | 0.9229 | -0.0171 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6168 | 0.6285 | -0.0117 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8588 / 0.6327 | 0.8031 / 0.5162 | 0.8165 / 0.5057 |
| This run at 10k, 8,192 | 0.8556 / 0.6310 | 0.8039 / 0.5170 | 0.8199 / 0.5079 |
| This run at 10k, 1,024 | 0.8765 / 0.6439 | 0.9329 / 0.5902 | 0.9585 / 0.5758 |
| run C (no L_rep) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| run C (no L_rep) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| run C (no L_rep) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 10k, 32,768 | 0.8859 / 0.6397 | 0.8730 / 0.5422 | 0.8826 / 0.5278 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 10k, 8,192 | 0.8819 / 0.6381 | 0.8728 / 0.5407 | 0.8837 / 0.5265 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 10k, 1,024 | 0.8976 / 0.6498 | 0.9591 / 0.6104 | 0.9962 / 0.6096 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 32,768 | 0.8991 / 0.6565 | 0.8019 / 0.5171 | 0.8211 / 0.5056 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 1,024 | 0.9354 / 0.6830 | 0.9694 / 0.6196 | 0.9956 / 0.5955 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 1,024 | 0.8926 / 0.6573 | 0.9568 / 0.6053 | 0.9716 / 0.5805 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 20k 0.8022 / 0.5471, 40k 0.7837 / 0.5396, 60k 0.7804 / 0.5377, 80k 0.7747 / 0.5361.
