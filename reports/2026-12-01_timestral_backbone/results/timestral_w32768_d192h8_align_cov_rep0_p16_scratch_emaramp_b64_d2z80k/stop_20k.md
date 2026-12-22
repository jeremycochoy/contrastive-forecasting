**20k stop** of `timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 192 (8 heads of 24), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16` in place of `--patch 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | run 1 (patch 32, width 192) at 20k |
|---|---|---|---|---|
| 32,768 | 0.8963 / 0.6257 | n/a | n/a | 0.9124 / 0.6238 |
| 8,192 | 0.8973 / 0.6253 | 0.8304 / 0.5648 | 0.8208 / 0.5613 | 0.9086 / 0.6216 |
| 1,024 | 0.9825 / 0.6940 | n/a | n/a | 0.9446 / 0.6522 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8963 | 0.9124 | -0.0161 | within noise |
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6257 | 0.6238 | +0.0019 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8973 | 0.8304 | +0.0669 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.6253 | 0.5648 | +0.0605 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8973 | 0.8208 | +0.0765 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.6253 | 0.5613 | +0.0640 | worse |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8973 | 0.9086 | -0.0113 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6253 | 0.6216 | +0.0037 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.9825 | 0.9446 | +0.0379 | worse |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.6940 | 0.6522 | +0.0418 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.9241 / 0.7141 | 0.8490 / 0.5316 | 0.8733 / 0.5212 |
| This run at 20k, 8,192 | 0.9202 / 0.7104 | 0.8550 / 0.5335 | 0.8814 / 0.5247 |
| This run at 20k, 1,024 | 0.9528 / 0.7361 | 1.0108 / 0.6512 | 1.0348 / 0.6339 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| run 1 (patch 32, width 192) at 20k, 32,768 | 0.9232 / 0.6875 | 0.9009 / 0.5642 | 0.8960 / 0.5346 |
| run 1 (patch 32, width 192) at 20k, 8,192 | 0.9155 / 0.6849 | 0.8988 / 0.5605 | 0.9004 / 0.5348 |
| run 1 (patch 32, width 192) at 20k, 1,024 | 0.9303 / 0.6976 | 0.9488 / 0.6026 | 0.9788 / 0.5917 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.9221): -0.0258, not above 0.0186.
