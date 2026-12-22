**20k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--width 256` in place of `--width 192`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | run 1 (patch 32, width 192) at 20k |
|---|---|---|---|---|
| 32,768 | 0.8977 / 0.6153 | n/a | n/a | 0.9124 / 0.6238 |
| 8,192 | 0.9020 / 0.6186 | 0.8304 / 0.5648 | 0.8208 / 0.5613 | 0.9086 / 0.6216 |
| 1,024 | 0.9512 / 0.6579 | n/a | n/a | 0.9446 / 0.6522 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8977 | 0.9124 | -0.0147 | within noise |
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6153 | 0.6238 | -0.0085 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.9020 | 0.8304 | +0.0716 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.6186 | 0.5648 | +0.0538 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.9020 | 0.8208 | +0.0812 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.6186 | 0.5613 | +0.0573 | worse |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.9020 | 0.9086 | -0.0066 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6186 | 0.6216 | -0.0030 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.9512 | 0.9446 | +0.0066 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6579 | 0.6522 | +0.0057 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.9178 / 0.6851 | 0.8656 / 0.5438 | 0.8784 / 0.5255 |
| This run at 20k, 8,192 | 0.9154 / 0.6854 | 0.8770 / 0.5491 | 0.8926 / 0.5328 |
| This run at 20k, 1,024 | 0.9273 / 0.6936 | 0.9613 / 0.6174 | 1.0060 / 0.6104 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| run 1 (patch 32, width 192) at 20k, 32,768 | 0.9232 / 0.6875 | 0.9009 / 0.5642 | 0.8960 / 0.5346 |
| run 1 (patch 32, width 192) at 20k, 8,192 | 0.9155 / 0.6849 | 0.8988 / 0.5605 | 0.9004 / 0.5348 |
| run 1 (patch 32, width 192) at 20k, 1,024 | 0.9303 / 0.6976 | 0.9488 / 0.6026 | 0.9788 / 0.5917 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.9348): -0.0371, not above 0.0186.
