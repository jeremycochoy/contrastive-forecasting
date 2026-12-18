**40k stop** of `timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 8 encoder and 8 forecaster layers, patch 16, width 192, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of red `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 40k | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | red (window 8,192) at 40k | run A (patch 16) at 40k | run C (w256, p16, block 64) at 40k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8187 / 0.5667 | n/a | n/a | n/a | 0.8699 / 0.5904 | 0.7988 / 0.5645 |
| 8,192 | 0.8239 / 0.5710 | 0.8039 / 0.5543 | 0.8106 / 0.5454 | 0.8096 / 0.5528 | 0.8741 / 0.5940 | 0.8052 / 0.5694 |
| 1,024 | 0.8629 / 0.6025 | n/a | n/a | 0.8427 / 0.5796 | 0.9632 / 0.6549 | 0.8643 / 0.6060 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run A (patch 16) at 40k | GM-MASE | 0.8187 | 0.8699 | -0.0512 | better |
| 32,768 | run A (patch 16) at 40k | GM-CRPS | 0.5667 | 0.5904 | -0.0237 | better |
| 32,768 | run C (w256, p16, block 64) at 40k | GM-MASE | 0.8187 | 0.7988 | +0.0199 | worse |
| 32,768 | run C (w256, p16, block 64) at 40k | GM-CRPS | 0.5667 | 0.5645 | +0.0022 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-MASE | 0.8239 | 0.8039 | +0.0200 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 40k | GM-CRPS | 0.5710 | 0.5543 | +0.0167 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-MASE | 0.8239 | 0.8106 | +0.0133 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k | GM-CRPS | 0.5710 | 0.5454 | +0.0256 | worse |
| 8,192 | red (window 8,192) at 40k | GM-MASE | 0.8239 | 0.8096 | +0.0143 | within noise |
| 8,192 | red (window 8,192) at 40k | GM-CRPS | 0.5710 | 0.5528 | +0.0182 | worse |
| 8,192 | run A (patch 16) at 40k | GM-MASE | 0.8239 | 0.8741 | -0.0502 | better |
| 8,192 | run A (patch 16) at 40k | GM-CRPS | 0.5710 | 0.5940 | -0.0230 | better |
| 8,192 | run C (w256, p16, block 64) at 40k | GM-MASE | 0.8239 | 0.8052 | +0.0187 | worse |
| 8,192 | run C (w256, p16, block 64) at 40k | GM-CRPS | 0.5710 | 0.5694 | +0.0016 | within noise |
| 1,024 | red (window 8,192) at 40k | GM-MASE | 0.8629 | 0.8427 | +0.0202 | worse |
| 1,024 | red (window 8,192) at 40k | GM-CRPS | 0.6025 | 0.5796 | +0.0229 | worse |
| 1,024 | run A (patch 16) at 40k | GM-MASE | 0.8629 | 0.9632 | -0.1003 | better |
| 1,024 | run A (patch 16) at 40k | GM-CRPS | 0.6025 | 0.6549 | -0.0524 | better |
| 1,024 | run C (w256, p16, block 64) at 40k | GM-MASE | 0.8629 | 0.8643 | -0.0014 | within noise |
| 1,024 | run C (w256, p16, block 64) at 40k | GM-CRPS | 0.6025 | 0.6060 | -0.0035 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8095 / 0.6130 | 0.8250 / 0.5182 | 0.8367 / 0.5047 |
| This run at 40k, 8,192 | 0.8087 / 0.6131 | 0.8390 / 0.5272 | 0.8494 / 0.5133 |
| This run at 40k, 1,024 | 0.8161 / 0.6238 | 0.9154 / 0.5839 | 0.9416 / 0.5678 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 40k, 8,192 | 0.8080 / 0.5825 | 0.8030 / 0.5023 | 0.8255 / 0.4985 |
| red (window 8,192) at 40k, 8,192 | 0.7799 / 0.5813 | 0.8424 / 0.5242 | 0.8581 / 0.5108 |
| red (window 8,192) at 40k, 1,024 | 0.7911 / 0.5914 | 0.9023 / 0.5741 | 0.9288 / 0.5551 |
| run A (patch 16) at 40k, 32,768 | 0.9009 / 0.6583 | 0.8236 / 0.5183 | 0.8383 / 0.5059 |
| run A (patch 16) at 40k, 8,192 | 0.8979 / 0.6570 | 0.8354 / 0.5268 | 0.8523 / 0.5145 |
| run A (patch 16) at 40k, 1,024 | 0.9282 / 0.6766 | 1.0002 / 0.6326 | 1.0222 / 0.6223 |
| run C (w256, p16, block 64) at 40k, 32,768 | 0.8110 / 0.6216 | 0.7765 / 0.5052 | 0.7895 / 0.4903 |
| run C (w256, p16, block 64) at 40k, 8,192 | 0.8113 / 0.6218 | 0.7860 / 0.5117 | 0.8088 / 0.5029 |
| run C (w256, p16, block 64) at 40k, 1,024 | 0.8235 / 0.6316 | 0.9121 / 0.5852 | 0.9294 / 0.5632 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8279): -0.0092, not above 0.0186.
