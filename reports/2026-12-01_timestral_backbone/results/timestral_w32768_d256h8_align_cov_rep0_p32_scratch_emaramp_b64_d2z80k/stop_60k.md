**60k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--width 256` in place of `--width 192`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | run 1 (patch 32, width 192) at 60k |
|---|---|---|---|---|
| 32,768 | 0.8692 / 0.6078 | n/a | n/a | 0.8945 / 0.6140 |
| 8,192 | 0.8784 / 0.6134 | 0.7875 / 0.5424 | 0.7758 / 0.5316 | 0.8939 / 0.6139 |
| 1,024 | 0.9221 / 0.6454 | n/a | n/a | 0.9285 / 0.6431 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.8692 | 0.8945 | -0.0253 | better |
| 32,768 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.6078 | 0.6140 | -0.0062 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8784 | 0.7875 | +0.0909 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.6134 | 0.5424 | +0.0710 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8784 | 0.7758 | +0.1026 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.6134 | 0.5316 | +0.0818 | worse |
| 8,192 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.8784 | 0.8939 | -0.0155 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.6134 | 0.6139 | -0.0005 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.9221 | 0.9285 | -0.0064 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.6454 | 0.6431 | +0.0023 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.8842 / 0.6762 | 0.8524 / 0.5412 | 0.8474 / 0.5160 |
| This run at 60k, 8,192 | 0.8848 / 0.6774 | 0.8652 / 0.5473 | 0.8750 / 0.5303 |
| This run at 60k, 1,024 | 0.8968 / 0.6890 | 0.9500 / 0.6020 | 0.9628 / 0.5830 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| run 1 (patch 32, width 192) at 60k, 32,768 | 0.9082 / 0.6742 | 0.8745 / 0.5531 | 0.8795 / 0.5334 |
| run 1 (patch 32, width 192) at 60k, 8,192 | 0.9024 / 0.6717 | 0.8791 / 0.5545 | 0.8864 / 0.5371 |
| run 1 (patch 32, width 192) at 60k, 1,024 | 0.9123 / 0.6868 | 0.9380 / 0.5981 | 0.9623 / 0.5820 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.8710): -0.0018, not above 0.0186.
