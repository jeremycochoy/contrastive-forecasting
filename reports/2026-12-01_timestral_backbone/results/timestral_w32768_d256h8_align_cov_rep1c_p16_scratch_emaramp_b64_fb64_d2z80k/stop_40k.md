**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` ([C] + L_rep: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with the positive pair removed; the flags of run C `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--rep-weight 1 --rep-positive constant`; the trainer on elisa GPU 0 (the Hub stream), the head and the scores on cf-513ar). 97 configs, GM-MASE / GM-CRPS. Lower is better.

During the elisa outage (08:23 to 11:38 UTC, 2026-12-21), the stream of [C] + L_rep drew 33 chunks again between steps 10,400 and 10,600 (after the 10k save). Thus its chunk order differs from run C from there. The data mix and the flags stay the same.

The decodes: our runs, the Timestral decode (score.py of e2c14843; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 40k | run C (no L_rep) at 40k | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|---|
| 32,768 | 0.7837 / 0.5396 | 0.7988 / 0.5645 | 0.8187 / 0.5667 | 0.7960 / 0.5483 | n/a |
| 8,192 | 0.7883 / 0.5440 | 0.8052 / 0.5694 | 0.8239 / 0.5710 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.8624 / 0.5879 | 0.8643 / 0.6060 | 0.8629 / 0.6025 | 0.8857 / 0.6020 | 0.8745 / 0.5896 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no L_rep) at 40k | GM-MASE | 0.7837 | 0.7988 | -0.0151 | within noise |
| 32,768 | run C (no L_rep) at 40k | GM-CRPS | 0.5396 | 0.5645 | -0.0249 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-MASE | 0.7837 | 0.8187 | -0.0350 | better |
| 32,768 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-CRPS | 0.5396 | 0.5667 | -0.0271 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7837 | 0.7960 | -0.0123 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5396 | 0.5483 | -0.0087 | within noise |
| 8,192 | run C (no L_rep) at 40k | GM-MASE | 0.7883 | 0.8052 | -0.0169 | within noise |
| 8,192 | run C (no L_rep) at 40k | GM-CRPS | 0.5440 | 0.5694 | -0.0254 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-MASE | 0.7883 | 0.8239 | -0.0356 | better |
| 8,192 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-CRPS | 0.5440 | 0.5710 | -0.0270 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.7883 | 0.8039 | -0.0156 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5440 | 0.5543 | -0.0103 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.7883 | 0.8106 | -0.0223 | better |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5440 | 0.5454 | -0.0014 | within noise |
| 1,024 | run C (no L_rep) at 40k | GM-MASE | 0.8624 | 0.8643 | -0.0019 | within noise |
| 1,024 | run C (no L_rep) at 40k | GM-CRPS | 0.5879 | 0.6060 | -0.0181 | better |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-MASE | 0.8624 | 0.8629 | -0.0005 | within noise |
| 1,024 | R32 (L_rep 1, width 192, 8 + 8 layers) at 40k | GM-CRPS | 0.5879 | 0.6025 | -0.0146 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8624 | 0.8857 | -0.0233 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5879 | 0.6020 | -0.0141 | better |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8624 | 0.8745 | -0.0121 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5879 | 0.5896 | -0.0017 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.7983 / 0.5815 | 0.7596 / 0.4984 | 0.7702 / 0.4804 |
| This run at 40k, 8,192 | 0.7947 / 0.5804 | 0.7695 / 0.5058 | 0.7905 / 0.4938 |
| This run at 40k, 1,024 | 0.8155 / 0.5964 | 0.9165 / 0.5849 | 0.9397 / 0.5689 |
| run C (no L_rep) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| run C (no L_rep) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| run C (no L_rep) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 40k, 32,768 | 0.8095 / 0.6130 | 0.8250 / 0.5182 | 0.8367 / 0.5047 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 40k, 8,192 | 0.8087 / 0.6131 | 0.8390 / 0.5272 | 0.8494 / 0.5133 |
| R32 (L_rep 1, width 192, 8 + 8 layers) at 40k, 1,024 | 0.8161 / 0.6238 | 0.9154 / 0.5839 | 0.9416 / 0.5678 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 32,768 | 0.8049 / 0.5965 | 0.7762 / 0.4973 | 0.7927 / 0.4850 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 1,024 | 0.8364 / 0.6206 | 0.9500 / 0.5915 | 0.9594 / 0.5656 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 1,024 | 0.8304 / 0.6045 | 0.9263 / 0.5818 | 0.9454 / 0.5598 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8372 / 0.5768, 20k 0.8022 / 0.5471, 60k 0.7804 / 0.5377, 80k 0.7747 / 0.5361.
