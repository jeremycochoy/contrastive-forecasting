**80k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), forecast blocks of 1 to 32 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of the dark purple run `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch 32 --forecast-block 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the 3 runs of ours, the Timestral decode (score.py of e2c14843, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 80k | the dark purple run (patch 16, blocks of up to 1,024 values) at 80k | the patch-32 width-256 run (blocks of up to 4,096 values) at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k |
|---|---|---|---|---|---|
| 32,768 | 0.8224 / 0.5622 | 0.7849 / 0.5464 | 0.8610 / 0.5992 | 0.7712 / 0.5310 | 0.7659 / 0.5283 |
| 8,192 | 0.8304 / 0.5692 | 0.7915 / 0.5512 | 0.8665 / 0.6019 | 0.7801 / 0.5379 | 0.7725 / 0.5318 |
| 1,024 | 0.8588 / 0.5887 | 0.8540 / 0.5916 | 0.9058 / 0.6299 | n/a | n/a |

This run minus the reference at the same context (32,768 and 8,192). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 80k | GM-MASE | 0.8224 | 0.7849 | +0.0375 | worse |
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 80k | GM-CRPS | 0.5622 | 0.5464 | +0.0158 | worse |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 80k | GM-MASE | 0.8224 | 0.8610 | -0.0386 | better |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 80k | GM-CRPS | 0.5622 | 0.5992 | -0.0370 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8224 | 0.7712 | +0.0512 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5622 | 0.5310 | +0.0312 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8224 | 0.7659 | +0.0565 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5622 | 0.5283 | +0.0339 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 80k | GM-MASE | 0.8304 | 0.7915 | +0.0389 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 80k | GM-CRPS | 0.5692 | 0.5512 | +0.0180 | worse |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 80k | GM-MASE | 0.8304 | 0.8665 | -0.0361 | better |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 80k | GM-CRPS | 0.5692 | 0.6019 | -0.0327 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8304 | 0.7801 | +0.0503 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5692 | 0.5379 | +0.0313 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8304 | 0.7725 | +0.0579 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5692 | 0.5318 | +0.0374 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8071 / 0.5951 | 0.8383 / 0.5323 | 0.8473 / 0.5116 |
| This run at 80k, 8,192 | 0.8065 / 0.5966 | 0.8553 / 0.5442 | 0.8703 / 0.5265 |
| This run at 80k, 1,024 | 0.8169 / 0.6046 | 0.9095 / 0.5816 | 0.9245 / 0.5555 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 80k, 32,768 | 0.8719 / 0.6593 | 0.8492 / 0.5422 | 0.8446 / 0.5157 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 80k, 8,192 | 0.8686 / 0.6573 | 0.8605 / 0.5464 | 0.8668 / 0.5265 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 80k, 1,024 | 0.8754 / 0.6658 | 0.9377 / 0.5946 | 0.9570 / 0.5770 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |

The full-context GM-MASE at 80k minus the best earlier stop (60k, 0.8286): -0.0062, not above 0.0186.
