**80k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), from scratch, the EMA ramp, L_rep weight 0; the flags of run 1 `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` with `--width 256` in place of `--width 192`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of e2c14843 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | run 1 (patch 32, width 192) at 80k |
|---|---|---|---|---|
| 32,768 | 0.8610 / 0.5992 | 0.7712 / 0.5310 | 0.7659 / 0.5283 | 0.8798 / 0.6002 |
| 8,192 | 0.8665 / 0.6019 | 0.7801 / 0.5379 | 0.7725 / 0.5318 | 0.8791 / 0.6008 |
| 1,024 | 0.9058 / 0.6299 | n/a | n/a | 0.9146 / 0.6268 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8610 | 0.7712 | +0.0898 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5992 | 0.5310 | +0.0682 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8610 | 0.7659 | +0.0951 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5992 | 0.5283 | +0.0709 | worse |
| 32,768 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.8610 | 0.8798 | -0.0188 | better |
| 32,768 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.5992 | 0.6002 | -0.0010 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8665 | 0.7801 | +0.0864 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.6019 | 0.5379 | +0.0640 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8665 | 0.7725 | +0.0940 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.6019 | 0.5318 | +0.0701 | worse |
| 8,192 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.8665 | 0.8791 | -0.0126 | within noise |
| 8,192 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.6019 | 0.6008 | +0.0011 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 80k | GM-MASE | 0.9058 | 0.9146 | -0.0088 | within noise |
| 1,024 | run 1 (patch 32, width 192) at 80k | GM-CRPS | 0.6299 | 0.6268 | +0.0031 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8719 / 0.6593 | 0.8492 / 0.5422 | 0.8446 / 0.5157 |
| This run at 80k, 8,192 | 0.8686 / 0.6573 | 0.8605 / 0.5464 | 0.8668 / 0.5265 |
| This run at 80k, 1,024 | 0.8754 / 0.6658 | 0.9377 / 0.5946 | 0.9570 / 0.5770 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| run 1 (patch 32, width 192) at 80k, 32,768 | 0.8878 / 0.6529 | 0.8662 / 0.5477 | 0.8725 / 0.5275 |
| run 1 (patch 32, width 192) at 80k, 8,192 | 0.8816 / 0.6505 | 0.8711 / 0.5502 | 0.8806 / 0.5328 |
| run 1 (patch 32, width 192) at 80k, 1,024 | 0.8951 / 0.6639 | 0.9269 / 0.5910 | 0.9549 / 0.5716 |

The full-context GM-MASE at 80k minus the best earlier stop (20k, 0.8977): -0.0367, not above 0.0186.
