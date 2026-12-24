**60k stop** of `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16 --width 256 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | run 1 (patch 32, width 192) at 60k | run A (patch 16) at 60k | run B (width 256) at 60k |
|---|---|---|---|---|---|---|
| 32,768 | 0.7889 / 0.5536 | n/a | n/a | 0.8945 / 0.6140 | 0.8597 / 0.6195 | 0.8692 / 0.6078 |
| 8,192 | 0.7973 / 0.5591 | 0.7875 / 0.5424 | 0.7758 / 0.5316 | 0.8939 / 0.6139 | 0.8636 / 0.6246 | 0.8784 / 0.6134 |
| 1,024 | 0.8613 / 0.6022 | n/a | n/a | 0.9285 / 0.6431 | 0.9620 / 0.6863 | 0.9221 / 0.6454 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.7889 | 0.8945 | -0.1056 | better |
| 32,768 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.5536 | 0.6140 | -0.0604 | better |
| 32,768 | run A (patch 16) at 60k | GM-MASE | 0.7889 | 0.8597 | -0.0708 | better |
| 32,768 | run A (patch 16) at 60k | GM-CRPS | 0.5536 | 0.6195 | -0.0659 | better |
| 32,768 | run B (width 256) at 60k | GM-MASE | 0.7889 | 0.8692 | -0.0803 | better |
| 32,768 | run B (width 256) at 60k | GM-CRPS | 0.5536 | 0.6078 | -0.0542 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7973 | 0.7875 | +0.0098 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5591 | 0.5424 | +0.0167 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7973 | 0.7758 | +0.0215 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5591 | 0.5316 | +0.0275 | worse |
| 8,192 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.7973 | 0.8939 | -0.0966 | better |
| 8,192 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.5591 | 0.6139 | -0.0548 | better |
| 8,192 | run A (patch 16) at 60k | GM-MASE | 0.7973 | 0.8636 | -0.0663 | better |
| 8,192 | run A (patch 16) at 60k | GM-CRPS | 0.5591 | 0.6246 | -0.0655 | better |
| 8,192 | run B (width 256) at 60k | GM-MASE | 0.7973 | 0.8784 | -0.0811 | better |
| 8,192 | run B (width 256) at 60k | GM-CRPS | 0.5591 | 0.6134 | -0.0543 | better |
| 1,024 | run 1 (patch 32, width 192) at 60k | GM-MASE | 0.8613 | 0.9285 | -0.0672 | better |
| 1,024 | run 1 (patch 32, width 192) at 60k | GM-CRPS | 0.6022 | 0.6431 | -0.0409 | better |
| 1,024 | run A (patch 16) at 60k | GM-MASE | 0.8613 | 0.9620 | -0.1007 | better |
| 1,024 | run A (patch 16) at 60k | GM-CRPS | 0.6022 | 0.6863 | -0.0841 | better |
| 1,024 | run B (width 256) at 60k | GM-MASE | 0.8613 | 0.9221 | -0.0608 | better |
| 1,024 | run B (width 256) at 60k | GM-CRPS | 0.6022 | 0.6454 | -0.0432 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| This run at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| This run at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| run 1 (patch 32, width 192) at 60k, 32,768 | 0.9082 / 0.6742 | 0.8745 / 0.5531 | 0.8795 / 0.5334 |
| run 1 (patch 32, width 192) at 60k, 8,192 | 0.9024 / 0.6717 | 0.8791 / 0.5545 | 0.8864 / 0.5371 |
| run 1 (patch 32, width 192) at 60k, 1,024 | 0.9123 / 0.6868 | 0.9380 / 0.5981 | 0.9623 / 0.5820 |
| run A (patch 16) at 60k, 32,768 | 0.9155 / 0.7241 | 0.7809 / 0.5095 | 0.8028 / 0.5005 |
| run A (patch 16) at 60k, 8,192 | 0.9135 / 0.7254 | 0.7905 / 0.5180 | 0.8142 / 0.5091 |
| run A (patch 16) at 60k, 1,024 | 0.9353 / 0.7439 | 0.9835 / 0.6254 | 1.0128 / 0.6099 |
| run B (width 256) at 60k, 32,768 | 0.8842 / 0.6762 | 0.8524 / 0.5412 | 0.8474 / 0.5160 |
| run B (width 256) at 60k, 8,192 | 0.8848 / 0.6774 | 0.8652 / 0.5473 | 0.8750 / 0.5303 |
| run B (width 256) at 60k, 1,024 | 0.8968 / 0.6890 | 0.9500 / 0.6020 | 0.9628 / 0.5830 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.7988): -0.0099, not above 0.0186.
