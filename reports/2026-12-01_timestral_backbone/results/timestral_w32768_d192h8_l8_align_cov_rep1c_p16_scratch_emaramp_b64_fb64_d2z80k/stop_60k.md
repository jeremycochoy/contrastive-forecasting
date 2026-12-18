**60k stop** of `timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 8 encoder and 8 forecaster layers, patch 16, width 192, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of red `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | red (window 8,192) at 60k | run A (patch 16) at 60k | run C (w256, p16, block 64) at 60k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8086 / 0.5489 | n/a | n/a | n/a | 0.8597 / 0.6195 | 0.7889 / 0.5536 |
| 8,192 | 0.8170 / 0.5550 | 0.7875 / 0.5424 | 0.7758 / 0.5316 | 0.7989 / 0.5457 | 0.8636 / 0.6246 | 0.7973 / 0.5591 |
| 1,024 | 0.8627 / 0.5966 | n/a | n/a | 0.8364 / 0.5745 | 0.9620 / 0.6863 | 0.8613 / 0.6022 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run A (patch 16) at 60k | GM-MASE | 0.8086 | 0.8597 | -0.0511 | better |
| 32,768 | run A (patch 16) at 60k | GM-CRPS | 0.5489 | 0.6195 | -0.0706 | better |
| 32,768 | run C (w256, p16, block 64) at 60k | GM-MASE | 0.8086 | 0.7889 | +0.0197 | worse |
| 32,768 | run C (w256, p16, block 64) at 60k | GM-CRPS | 0.5489 | 0.5536 | -0.0047 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8170 | 0.7875 | +0.0295 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5550 | 0.5424 | +0.0126 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8170 | 0.7758 | +0.0412 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5550 | 0.5316 | +0.0234 | worse |
| 8,192 | red (window 8,192) at 60k | GM-MASE | 0.8170 | 0.7989 | +0.0181 | within noise |
| 8,192 | red (window 8,192) at 60k | GM-CRPS | 0.5550 | 0.5457 | +0.0093 | within noise |
| 8,192 | run A (patch 16) at 60k | GM-MASE | 0.8170 | 0.8636 | -0.0466 | better |
| 8,192 | run A (patch 16) at 60k | GM-CRPS | 0.5550 | 0.6246 | -0.0696 | better |
| 8,192 | run C (w256, p16, block 64) at 60k | GM-MASE | 0.8170 | 0.7973 | +0.0197 | worse |
| 8,192 | run C (w256, p16, block 64) at 60k | GM-CRPS | 0.5550 | 0.5591 | -0.0041 | within noise |
| 1,024 | red (window 8,192) at 60k | GM-MASE | 0.8627 | 0.8364 | +0.0263 | worse |
| 1,024 | red (window 8,192) at 60k | GM-CRPS | 0.5966 | 0.5745 | +0.0221 | worse |
| 1,024 | run A (patch 16) at 60k | GM-MASE | 0.8627 | 0.9620 | -0.0993 | better |
| 1,024 | run A (patch 16) at 60k | GM-CRPS | 0.5966 | 0.6863 | -0.0897 | better |
| 1,024 | run C (w256, p16, block 64) at 60k | GM-MASE | 0.8627 | 0.8613 | +0.0014 | within noise |
| 1,024 | run C (w256, p16, block 64) at 60k | GM-CRPS | 0.5966 | 0.6022 | -0.0056 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7977 / 0.5866 | 0.8171 / 0.5100 | 0.8290 / 0.4965 |
| This run at 60k, 8,192 | 0.7983 / 0.5875 | 0.8368 / 0.5225 | 0.8475 / 0.5080 |
| This run at 60k, 1,024 | 0.8113 / 0.6050 | 0.9236 / 0.5952 | 0.9466 / 0.5766 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| red (window 8,192) at 60k, 8,192 | 0.7699 / 0.5725 | 0.8338 / 0.5206 | 0.8431 / 0.5044 |
| red (window 8,192) at 60k, 1,024 | 0.7840 / 0.5847 | 0.9025 / 0.5730 | 0.9182 / 0.5502 |
| run A (patch 16) at 60k, 32,768 | 0.9155 / 0.7241 | 0.7809 / 0.5095 | 0.8028 / 0.5005 |
| run A (patch 16) at 60k, 8,192 | 0.9135 / 0.7254 | 0.7905 / 0.5180 | 0.8142 / 0.5091 |
| run A (patch 16) at 60k, 1,024 | 0.9353 / 0.7439 | 0.9835 / 0.6254 | 1.0128 / 0.6099 |
| run C (w256, p16, block 64) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| run C (w256, p16, block 64) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| run C (w256, p16, block 64) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.8187): -0.0101, not above 0.0186.
