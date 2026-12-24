**80k stop** of `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--patch 16 --width 256 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | run 1 (patch 32, width 192) at 80k | run A (patch 16) at 80k | run B (width 256) at 80k |
|---|---|---|---|---|---|---|
| 32,768 | 0.7849 / 0.5464 | 0.7712 / 0.5310 | 0.7659 / 0.5283 | 0.8798 / 0.6002 | 0.8504 / 0.6154 | 0.8610 / 0.5992 |
| 8,192 | 0.7915 / 0.5512 | 0.7801 / 0.5379 | 0.7725 / 0.5318 | 0.8791 / 0.6008 | 0.8529 / 0.6195 | 0.8665 / 0.6019 |
| 1,024 | 0.8540 / 0.5916 | n/a | n/a | 0.9146 / 0.6268 | 0.9439 / 0.6733 | 0.9058 / 0.6299 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7849 | 0.7712 | +0.0137 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5464 | 0.5310 | +0.0154 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7849 | 0.7659 | +0.0190 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5464 | 0.5283 | +0.0181 | worse |
| 32,768 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.7849 | 0.8798 | -0.0949 | better |
| 32,768 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.5464 | 0.6002 | -0.0538 | better |
| 32,768 | run A (patch 16) at 80k | GM-MASE | 0.7849 | 0.8504 | -0.0655 | better |
| 32,768 | run A (patch 16) at 80k | GM-CRPS | 0.5464 | 0.6154 | -0.0690 | better |
| 32,768 | run B (width 256) at 80k | GM-MASE | 0.7849 | 0.8610 | -0.0761 | better |
| 32,768 | run B (width 256) at 80k | GM-CRPS | 0.5464 | 0.5992 | -0.0528 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.7915 | 0.7801 | +0.0114 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5512 | 0.5379 | +0.0133 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.7915 | 0.7725 | +0.0190 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5512 | 0.5318 | +0.0194 | worse |
| 8,192 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.7915 | 0.8791 | -0.0876 | better |
| 8,192 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.5512 | 0.6008 | -0.0496 | better |
| 8,192 | run A (patch 16) at 80k | GM-MASE | 0.7915 | 0.8529 | -0.0614 | better |
| 8,192 | run A (patch 16) at 80k | GM-CRPS | 0.5512 | 0.6195 | -0.0683 | better |
| 8,192 | run B (width 256) at 80k | GM-MASE | 0.7915 | 0.8665 | -0.0750 | better |
| 8,192 | run B (width 256) at 80k | GM-CRPS | 0.5512 | 0.6019 | -0.0507 | better |
| 1,024 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.8540 | 0.9146 | -0.0606 | better |
| 1,024 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.5916 | 0.6268 | -0.0352 | better |
| 1,024 | run A (patch 16) at 80k | GM-MASE | 0.8540 | 0.9439 | -0.0899 | better |
| 1,024 | run A (patch 16) at 80k | GM-CRPS | 0.5916 | 0.6733 | -0.0817 | better |
| 1,024 | run B (width 256) at 80k | GM-MASE | 0.8540 | 0.9058 | -0.0518 | better |
| 1,024 | run B (width 256) at 80k | GM-CRPS | 0.5916 | 0.6299 | -0.0383 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| This run at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| This run at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| run 1 (patch 32, width 192) at 80k, 32,768 | 0.8878 / 0.6529 | 0.8662 / 0.5477 | 0.8725 / 0.5275 |
| run 1 (patch 32, width 192) at 80k, 8,192 | 0.8816 / 0.6505 | 0.8711 / 0.5502 | 0.8806 / 0.5328 |
| run 1 (patch 32, width 192) at 80k, 1,024 | 0.8951 / 0.6639 | 0.9269 / 0.5910 | 0.9549 / 0.5716 |
| run A (patch 16) at 80k, 32,768 | 0.8982 / 0.7175 | 0.7815 / 0.5086 | 0.8019 / 0.4980 |
| run A (patch 16) at 80k, 8,192 | 0.8972 / 0.7180 | 0.7876 / 0.5156 | 0.8088 / 0.5057 |
| run A (patch 16) at 80k, 1,024 | 0.9189 / 0.7382 | 0.9649 / 0.6064 | 0.9907 / 0.5873 |
| run B (width 256) at 80k, 32,768 | 0.8719 / 0.6593 | 0.8492 / 0.5422 | 0.8446 / 0.5157 |
| run B (width 256) at 80k, 8,192 | 0.8686 / 0.6573 | 0.8605 / 0.5464 | 0.8668 / 0.5265 |
| run B (width 256) at 80k, 1,024 | 0.8754 / 0.6658 | 0.9377 / 0.5946 | 0.9570 / 0.5770 |

The full-context GM-MASE at 80k minus the best earlier stop (10k, 0.8472): -0.0623, not above 0.0186.
