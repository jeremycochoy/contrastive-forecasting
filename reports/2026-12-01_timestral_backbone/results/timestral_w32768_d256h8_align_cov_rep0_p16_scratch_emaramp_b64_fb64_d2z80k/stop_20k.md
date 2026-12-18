**20k stop** of `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16 --width 256 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | run 1 (patch 32, width 192) at 20k | run A (patch 16) at 20k | run B (width 256) at 20k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8095 / 0.5507 | n/a | n/a | 0.9124 / 0.6238 | 0.8963 / 0.6257 | 0.8977 / 0.6153 |
| 8,192 | 0.8179 / 0.5556 | 0.8304 / 0.5648 | 0.8208 / 0.5613 | 0.9086 / 0.6216 | 0.8973 / 0.6253 | 0.9020 / 0.6186 |
| 1,024 | 0.8754 / 0.5962 | n/a | n/a | 0.9446 / 0.6522 | 0.9825 / 0.6940 | 0.9512 / 0.6579 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8095 | 0.9124 | -0.1029 | better |
| 32,768 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.5507 | 0.6238 | -0.0731 | better |
| 32,768 | run A (patch 16) at 20k | GM-MASE | 0.8095 | 0.8963 | -0.0868 | better |
| 32,768 | run A (patch 16) at 20k | GM-CRPS | 0.5507 | 0.6257 | -0.0750 | better |
| 32,768 | run B (width 256) at 20k | GM-MASE | 0.8095 | 0.8977 | -0.0882 | better |
| 32,768 | run B (width 256) at 20k | GM-CRPS | 0.5507 | 0.6153 | -0.0646 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8179 | 0.8304 | -0.0125 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5556 | 0.5648 | -0.0092 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8179 | 0.8208 | -0.0029 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5556 | 0.5613 | -0.0057 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8179 | 0.9086 | -0.0907 | better |
| 8,192 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.5556 | 0.6216 | -0.0660 | better |
| 8,192 | run A (patch 16) at 20k | GM-MASE | 0.8179 | 0.8973 | -0.0794 | better |
| 8,192 | run A (patch 16) at 20k | GM-CRPS | 0.5556 | 0.6253 | -0.0697 | better |
| 8,192 | run B (width 256) at 20k | GM-MASE | 0.8179 | 0.9020 | -0.0841 | better |
| 8,192 | run B (width 256) at 20k | GM-CRPS | 0.5556 | 0.6186 | -0.0630 | better |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-MASE | 0.8754 | 0.9446 | -0.0692 | better |
| 1,024 | run 1 (patch 32, width 192) at 20k | GM-CRPS | 0.5962 | 0.6522 | -0.0560 | better |
| 1,024 | run A (patch 16) at 20k | GM-MASE | 0.8754 | 0.9825 | -0.1071 | better |
| 1,024 | run A (patch 16) at 20k | GM-CRPS | 0.5962 | 0.6940 | -0.0978 | better |
| 1,024 | run B (width 256) at 20k | GM-MASE | 0.8754 | 0.9512 | -0.0758 | better |
| 1,024 | run B (width 256) at 20k | GM-CRPS | 0.5962 | 0.6579 | -0.0617 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| This run at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| This run at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |
| run 1 (patch 32, width 192) at 20k, 32,768 | 0.9232 / 0.6875 | 0.9009 / 0.5642 | 0.8960 / 0.5346 |
| run 1 (patch 32, width 192) at 20k, 8,192 | 0.9155 / 0.6849 | 0.8988 / 0.5605 | 0.9004 / 0.5348 |
| run 1 (patch 32, width 192) at 20k, 1,024 | 0.9303 / 0.6976 | 0.9488 / 0.6026 | 0.9788 / 0.5917 |
| run A (patch 16) at 20k, 32,768 | 0.9241 / 0.7141 | 0.8490 / 0.5316 | 0.8733 / 0.5212 |
| run A (patch 16) at 20k, 8,192 | 0.9202 / 0.7104 | 0.8550 / 0.5335 | 0.8814 / 0.5247 |
| run A (patch 16) at 20k, 1,024 | 0.9528 / 0.7361 | 1.0108 / 0.6512 | 1.0348 / 0.6339 |
| run B (width 256) at 20k, 32,768 | 0.9178 / 0.6851 | 0.8656 / 0.5438 | 0.8784 / 0.5255 |
| run B (width 256) at 20k, 8,192 | 0.9154 / 0.6854 | 0.8770 / 0.5491 | 0.8926 / 0.5328 |
| run B (width 256) at 20k, 1,024 | 0.9273 / 0.6936 | 0.9613 / 0.6174 | 1.0060 / 0.6104 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.8472): -0.0377, not above 0.0186.
