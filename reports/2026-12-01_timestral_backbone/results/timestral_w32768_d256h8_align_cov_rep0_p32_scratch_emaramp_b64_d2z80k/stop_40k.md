**40k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--width 256` in place of `--width 192`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | run 1 (patch 32, width 192) at 40k |
|---|---|---|---|---|
| 32,768 | 0.8710 / 0.5934 | n/a | n/a | 0.8888 / 0.6096 |
| 8,192 | 0.8761 / 0.5985 | 0.8039 / 0.5543 | 0.8106 / 0.5454 | 0.8902 / 0.6096 |
| 1,024 | 0.9157 / 0.6262 | n/a | n/a | 0.9275 / 0.6376 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.8710 | 0.8888 | -0.0178 | within noise |
| 32,768 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.5934 | 0.6096 | -0.0162 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8761 | 0.8039 | +0.0722 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5985 | 0.5543 | +0.0442 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8761 | 0.8106 | +0.0655 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5985 | 0.5454 | +0.0531 | worse |
| 8,192 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.8761 | 0.8902 | -0.0141 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.5985 | 0.6096 | -0.0111 | better |
| 1,024 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.9157 | 0.9275 | -0.0118 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.6262 | 0.6376 | -0.0114 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8806 / 0.6462 | 0.8559 / 0.5399 | 0.8611 / 0.5218 |
| This run at 40k, 8,192 | 0.8797 / 0.6475 | 0.8659 / 0.5466 | 0.8771 / 0.5333 |
| This run at 40k, 1,024 | 0.8880 / 0.6542 | 0.9384 / 0.5984 | 0.9687 / 0.5842 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| run 1 (patch 32, width 192) at 40k, 32,768 | 0.9009 / 0.6695 | 0.8740 / 0.5526 | 0.8727 / 0.5261 |
| run 1 (patch 32, width 192) at 40k, 8,192 | 0.8960 / 0.6661 | 0.8801 / 0.5534 | 0.8851 / 0.5322 |
| run 1 (patch 32, width 192) at 40k, 1,024 | 0.9083 / 0.6761 | 0.9384 / 0.5981 | 0.9683 / 0.5828 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8977): -0.0267, not above 0.0186.
