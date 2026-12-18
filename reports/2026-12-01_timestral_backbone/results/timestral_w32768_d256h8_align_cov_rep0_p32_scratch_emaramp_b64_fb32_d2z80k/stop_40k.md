**40k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), forecast blocks of 1 to 32 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of the dark purple run `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch 32 --forecast-block 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the 3 runs of ours, the Timestral decode (score.py of e2c14843, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 40k | the dark purple run (patch 16, blocks of up to 1,024 values) at 40k | the patch-32 width-256 run (blocks of up to 4,096 values) at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k |
|---|---|---|---|---|---|
| 32,768 | 0.8404 / 0.5725 | 0.7988 / 0.5645 | 0.8710 / 0.5934 | n/a | n/a |
| 8,192 | 0.8463 / 0.5785 | 0.8052 / 0.5694 | 0.8761 / 0.5985 | 0.8039 / 0.5543 | 0.8106 / 0.5454 |
| 1,024 | 0.8807 / 0.6022 | 0.8643 / 0.6060 | 0.9157 / 0.6262 | n/a | n/a |

This run minus the reference at the same context (32,768 and 8,192). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 40k | GM-MASE | 0.8404 | 0.7988 | +0.0416 | worse |
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 40k | GM-CRPS | 0.5725 | 0.5645 | +0.0080 | within noise |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 40k | GM-MASE | 0.8404 | 0.8710 | -0.0306 | better |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 40k | GM-CRPS | 0.5725 | 0.5934 | -0.0209 | better |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 40k | GM-MASE | 0.8463 | 0.8052 | +0.0411 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 40k | GM-CRPS | 0.5785 | 0.5694 | +0.0091 | within noise |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 40k | GM-MASE | 0.8463 | 0.8761 | -0.0298 | better |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 40k | GM-CRPS | 0.5785 | 0.5985 | -0.0200 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8463 | 0.8039 | +0.0424 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5785 | 0.5543 | +0.0242 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8463 | 0.8106 | +0.0357 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5785 | 0.5454 | +0.0331 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8354 / 0.6123 | 0.8430 / 0.5353 | 0.8511 / 0.5136 |
| This run at 40k, 8,192 | 0.8342 / 0.6137 | 0.8568 / 0.5460 | 0.8680 / 0.5252 |
| This run at 40k, 1,024 | 0.8485 / 0.6214 | 0.9156 / 0.5884 | 0.9338 / 0.5677 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 40k, 32,768 | 0.8806 / 0.6462 | 0.8559 / 0.5399 | 0.8611 / 0.5218 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 40k, 8,192 | 0.8797 / 0.6475 | 0.8659 / 0.5466 | 0.8771 / 0.5333 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 40k, 1,024 | 0.8880 / 0.6542 | 0.9384 / 0.5984 | 0.9687 / 0.5842 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8517): -0.0113, not above 0.0186.
