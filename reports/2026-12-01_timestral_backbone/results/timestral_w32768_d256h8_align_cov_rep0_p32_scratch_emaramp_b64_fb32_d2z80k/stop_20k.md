**20k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), forecast blocks of 1 to 32 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of the dark purple run `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch 32 --forecast-block 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the 3 runs of ours, the Timestral decode (score.py of e2c14843, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 20k | the dark purple run (patch 16, blocks of up to 1,024 values) at 20k | the patch-32 width-256 run (blocks of up to 4,096 values) at 20k | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k |
|---|---|---|---|---|---|
| 32,768 | 0.8517 / 0.5795 | 0.8095 / 0.5507 | 0.8977 / 0.6153 | n/a | n/a |
| 8,192 | 0.8573 / 0.5815 | 0.8179 / 0.5556 | 0.9020 / 0.6186 | 0.8304 / 0.5648 | 0.8208 / 0.5613 |
| 1,024 | 0.8882 / 0.6061 | 0.8754 / 0.5962 | 0.9512 / 0.6579 | n/a | n/a |

This run minus the reference at the same context (32,768 and 8,192). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 20k | GM-MASE | 0.8517 | 0.8095 | +0.0422 | worse |
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 20k | GM-CRPS | 0.5795 | 0.5507 | +0.0288 | worse |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 20k | GM-MASE | 0.8517 | 0.8977 | -0.0460 | better |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 20k | GM-CRPS | 0.5795 | 0.6153 | -0.0358 | better |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 20k | GM-MASE | 0.8573 | 0.8179 | +0.0394 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 20k | GM-CRPS | 0.5815 | 0.5556 | +0.0259 | worse |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 20k | GM-MASE | 0.8573 | 0.9020 | -0.0447 | better |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 20k | GM-CRPS | 0.5815 | 0.6186 | -0.0371 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-MASE | 0.8573 | 0.8304 | +0.0269 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 20k | GM-CRPS | 0.5815 | 0.5648 | +0.0167 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-MASE | 0.8573 | 0.8208 | +0.0365 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k | GM-CRPS | 0.5815 | 0.5613 | +0.0202 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8469 / 0.6207 | 0.8533 / 0.5398 | 0.8629 / 0.5196 |
| This run at 20k, 8,192 | 0.8460 / 0.6187 | 0.8628 / 0.5439 | 0.8822 / 0.5286 |
| This run at 20k, 1,024 | 0.8517 / 0.6217 | 0.9229 / 0.5931 | 0.9542 / 0.5795 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 20k, 32,768 | 0.8145 / 0.5937 | 0.7967 / 0.5069 | 0.8093 / 0.4914 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 20k, 8,192 | 0.8153 / 0.5945 | 0.8110 / 0.5135 | 0.8318 / 0.5035 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 20k, 1,024 | 0.8306 / 0.6068 | 0.9252 / 0.5900 | 0.9505 / 0.5754 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 20k, 32,768 | 0.9178 / 0.6851 | 0.8656 / 0.5438 | 0.8784 / 0.5255 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 20k, 8,192 | 0.9154 / 0.6854 | 0.8770 / 0.5491 | 0.8926 / 0.5328 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 20k, 1,024 | 0.9273 / 0.6936 | 0.9613 / 0.6174 | 1.0060 / 0.6104 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 20k, 8,192 | 0.8322 / 0.6078 | 0.7976 / 0.5113 | 0.8147 / 0.5003 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.8725): -0.0208, not above 0.0186.
