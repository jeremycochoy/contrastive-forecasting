**10k stop** of `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` (orange with the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp; the flags of orange `timestral_w32768_d256h8_tau25_cw20_matched_norep_cov_p16_scratch_emaramp_b64_fb64_d2z80k` with `--latent-sphere true` (code f2c21236); the local copy, the trainer, the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 10k | run C (no L_rep) at 10k | [C] + L_rep at 10k | blue with the sphere at 10k | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8562 / 0.5848 | 0.8472 / 0.5968 | 0.8372 / 0.5768 | 0.8299 / 0.5770 | 0.8600 / 0.5892 | 0.8426 / 0.5742 |
| 8,192 | 0.8542 / 0.5813 | 0.8493 / 0.5965 | 0.8364 / 0.5766 | 0.8299 / 0.5765 | 0.8626 / 0.5904 | 0.8493 / 0.5778 |
| 1,024 | 0.9164 / 0.6238 | 0.9195 / 0.6437 | 0.9058 / 0.6168 | 0.9117 / 0.6300 | 0.9555 / 0.6492 | 0.9229 / 0.6285 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 10k | GM-MASE | 0.8562 | 0.8472 | +0.0090 | within noise |
| 32,768 | run C (no L_rep) at 10k | GM-CRPS | 0.5848 | 0.5968 | -0.0120 | better |
| 32,768 | [C] + L_rep at 10k | GM-MASE | 0.8562 | 0.8372 | +0.0190 | worse |
| 32,768 | [C] + L_rep at 10k | GM-CRPS | 0.5848 | 0.5768 | +0.0080 | within noise |
| 32,768 | blue with the sphere at 10k | GM-MASE | 0.8562 | 0.8299 | +0.0263 | worse |
| 32,768 | blue with the sphere at 10k | GM-CRPS | 0.5848 | 0.5770 | +0.0078 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8562 | 0.8600 | -0.0038 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5848 | 0.5892 | -0.0044 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8562 | 0.8426 | +0.0136 | within noise |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5848 | 0.5742 | +0.0106 | worse |
| 8,192 | run C (no L_rep) at 10k | GM-MASE | 0.8542 | 0.8493 | +0.0049 | within noise |
| 8,192 | run C (no L_rep) at 10k | GM-CRPS | 0.5813 | 0.5965 | -0.0152 | better |
| 8,192 | [C] + L_rep at 10k | GM-MASE | 0.8542 | 0.8364 | +0.0178 | within noise |
| 8,192 | [C] + L_rep at 10k | GM-CRPS | 0.5813 | 0.5766 | +0.0047 | within noise |
| 8,192 | blue with the sphere at 10k | GM-MASE | 0.8542 | 0.8299 | +0.0243 | worse |
| 8,192 | blue with the sphere at 10k | GM-CRPS | 0.5813 | 0.5765 | +0.0048 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.8542 | 0.8626 | -0.0084 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.5813 | 0.5904 | -0.0091 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.8542 | 0.8493 | +0.0049 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.5813 | 0.5778 | +0.0035 | within noise |
| 1,024 | run C (no L_rep) at 10k | GM-MASE | 0.9164 | 0.9195 | -0.0031 | within noise |
| 1,024 | run C (no L_rep) at 10k | GM-CRPS | 0.6238 | 0.6437 | -0.0199 | better |
| 1,024 | [C] + L_rep at 10k | GM-MASE | 0.9164 | 0.9058 | +0.0106 | within noise |
| 1,024 | [C] + L_rep at 10k | GM-CRPS | 0.6238 | 0.6168 | +0.0070 | within noise |
| 1,024 | blue with the sphere at 10k | GM-MASE | 0.9164 | 0.9117 | +0.0047 | within noise |
| 1,024 | blue with the sphere at 10k | GM-CRPS | 0.6238 | 0.6300 | -0.0062 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-MASE | 0.9164 | 0.9555 | -0.0391 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 10k | GM-CRPS | 0.6238 | 0.6492 | -0.0254 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-MASE | 0.9164 | 0.9229 | -0.0065 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k | GM-CRPS | 0.6238 | 0.6285 | -0.0047 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.8724 / 0.6388 | 0.8258 / 0.5256 | 0.8451 / 0.5165 |
| This run at 10k, 8,192 | 0.8661 / 0.6340 | 0.8273 / 0.5224 | 0.8505 / 0.5153 |
| This run at 10k, 1,024 | 0.8840 / 0.6476 | 0.9514 / 0.6014 | 0.9697 / 0.5864 |
| run C (no L_rep) at 10k, 32,768 | 0.8702 / 0.6661 | 0.8083 / 0.5235 | 0.8277 / 0.5103 |
| run C (no L_rep) at 10k, 8,192 | 0.8700 / 0.6650 | 0.8115 / 0.5228 | 0.8344 / 0.5121 |
| run C (no L_rep) at 10k, 1,024 | 0.8829 / 0.6762 | 0.9554 / 0.6115 | 0.9842 / 0.5957 |
| [C] + L_rep at 10k, 32,768 | 0.8588 / 0.6327 | 0.8031 / 0.5162 | 0.8165 / 0.5057 |
| [C] + L_rep at 10k, 8,192 | 0.8556 / 0.6310 | 0.8039 / 0.5170 | 0.8199 / 0.5079 |
| [C] + L_rep at 10k, 1,024 | 0.8765 / 0.6439 | 0.9329 / 0.5902 | 0.9585 / 0.5758 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 32,768 | 0.8991 / 0.6565 | 0.8019 / 0.5171 | 0.8211 / 0.5056 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 10k, 1,024 | 0.9354 / 0.6830 | 0.9694 / 0.6196 | 0.9956 / 0.5955 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 32,768 | 0.8693 / 0.6338 | 0.8035 / 0.5109 | 0.8143 / 0.4982 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 8,192 | 0.8671 / 0.6321 | 0.8159 / 0.5170 | 0.8373 / 0.5105 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 10k, 1,024 | 0.8926 / 0.6573 | 0.9568 / 0.6053 | 0.9716 / 0.5805 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 80k 0.7737 / 0.5344.
