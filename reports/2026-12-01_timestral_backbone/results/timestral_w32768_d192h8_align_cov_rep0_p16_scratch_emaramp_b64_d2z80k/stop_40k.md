**40k stop** of `timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 192 (8 heads of 24), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16` in place of `--patch 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | run 1 (patch 32, width 192) at 40k |
|---|---|---|---|---|
| 32,768 | 0.8699 / 0.5904 | n/a | n/a | 0.8888 / 0.6096 |
| 8,192 | 0.8741 / 0.5940 | 0.8039 / 0.5543 | 0.8106 / 0.5454 | 0.8902 / 0.6096 |
| 1,024 | 0.9632 / 0.6549 | n/a | n/a | 0.9275 / 0.6376 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.8699 | 0.8888 | -0.0189 | better |
| 32,768 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.5904 | 0.6096 | -0.0192 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8741 | 0.8039 | +0.0702 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5940 | 0.5543 | +0.0397 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8741 | 0.8106 | +0.0635 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5940 | 0.5454 | +0.0486 | worse |
| 8,192 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.8741 | 0.8902 | -0.0161 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.5940 | 0.6096 | -0.0156 | better |
| 1,024 | run 1 (patch 32, width 192) at 40k | GM-MASE | 0.9632 | 0.9275 | +0.0357 | worse |
| 1,024 | run 1 (patch 32, width 192) at 40k | GM-CRPS | 0.6549 | 0.6376 | +0.0173 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9009 / 0.6583 | 0.8236 / 0.5183 | 0.8383 / 0.5059 |
| This run at 40k, 8,192 | 0.8979 / 0.6570 | 0.8354 / 0.5268 | 0.8523 / 0.5145 |
| This run at 40k, 1,024 | 0.9282 / 0.6766 | 1.0002 / 0.6326 | 1.0222 / 0.6223 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| run 1 (patch 32, width 192) at 40k, 32,768 | 0.9009 / 0.6695 | 0.8740 / 0.5526 | 0.8727 / 0.5261 |
| run 1 (patch 32, width 192) at 40k, 8,192 | 0.8960 / 0.6661 | 0.8801 / 0.5534 | 0.8851 / 0.5322 |
| run 1 (patch 32, width 192) at 40k, 1,024 | 0.9083 / 0.6761 | 0.9384 / 0.5981 | 0.9683 / 0.5828 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8963): -0.0264, not above 0.0186.
