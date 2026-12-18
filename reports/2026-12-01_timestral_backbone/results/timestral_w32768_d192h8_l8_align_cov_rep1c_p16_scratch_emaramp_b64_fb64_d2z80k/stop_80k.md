**80k stop** of `timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k` (window 32,768, batch 64, 8 encoder and 8 forecaster layers, patch 16, width 192, forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of red `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --forecast-block 64`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run and run 1, the Timestral decode (score.py of 8090b8a0 and of 8090b8a0, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 80k | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | red (window 8,192) at 80k | run A (patch 16) at 80k | run C (w256, p16, block 64) at 80k |
|---|---|---|---|---|---|---|
| 32,768 | 0.8025 / 0.5479 | 0.7712 / 0.5310 | 0.7659 / 0.5283 | n/a | 0.8504 / 0.6154 | 0.7849 / 0.5464 |
| 8,192 | 0.8111 / 0.5547 | 0.7801 / 0.5379 | 0.7725 / 0.5318 | 0.8088 / 0.5569 | 0.8529 / 0.6195 | 0.7915 / 0.5512 |
| 1,024 | 0.8515 / 0.5871 | n/a | n/a | 0.8352 / 0.5733 | 0.9439 / 0.6733 | 0.8540 / 0.5916 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8025 | 0.7712 | +0.0313 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5479 | 0.5310 | +0.0169 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8025 | 0.7659 | +0.0366 | worse |
| 32,768 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5479 | 0.5283 | +0.0196 | worse |
| 32,768 | run A (patch 16) at 80k | GM-MASE | 0.8025 | 0.8504 | -0.0479 | better |
| 32,768 | run A (patch 16) at 80k | GM-CRPS | 0.5479 | 0.6154 | -0.0675 | better |
| 32,768 | run C (w256, p16, block 64) at 80k | GM-MASE | 0.8025 | 0.7849 | +0.0176 | within noise |
| 32,768 | run C (w256, p16, block 64) at 80k | GM-CRPS | 0.5479 | 0.5464 | +0.0015 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-MASE | 0.8111 | 0.7801 | +0.0310 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 80k | GM-CRPS | 0.5547 | 0.5379 | +0.0168 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-MASE | 0.8111 | 0.7725 | +0.0386 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k | GM-CRPS | 0.5547 | 0.5318 | +0.0229 | worse |
| 8,192 | red (window 8,192) at 80k | GM-MASE | 0.8111 | 0.8088 | +0.0023 | within noise |
| 8,192 | red (window 8,192) at 80k | GM-CRPS | 0.5547 | 0.5569 | -0.0022 | within noise |
| 8,192 | run A (patch 16) at 80k | GM-MASE | 0.8111 | 0.8529 | -0.0418 | better |
| 8,192 | run A (patch 16) at 80k | GM-CRPS | 0.5547 | 0.6195 | -0.0648 | better |
| 8,192 | run C (w256, p16, block 64) at 80k | GM-MASE | 0.8111 | 0.7915 | +0.0196 | worse |
| 8,192 | run C (w256, p16, block 64) at 80k | GM-CRPS | 0.5547 | 0.5512 | +0.0035 | within noise |
| 1,024 | red (window 8,192) at 80k | GM-MASE | 0.8515 | 0.8352 | +0.0163 | within noise |
| 1,024 | red (window 8,192) at 80k | GM-CRPS | 0.5871 | 0.5733 | +0.0138 | worse |
| 1,024 | run A (patch 16) at 80k | GM-MASE | 0.8515 | 0.9439 | -0.0924 | better |
| 1,024 | run A (patch 16) at 80k | GM-CRPS | 0.5871 | 0.6733 | -0.0862 | better |
| 1,024 | run C (w256, p16, block 64) at 80k | GM-MASE | 0.8515 | 0.8540 | -0.0025 | within noise |
| 1,024 | run C (w256, p16, block 64) at 80k | GM-CRPS | 0.5871 | 0.5916 | -0.0045 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7899 / 0.5856 | 0.8102 / 0.5074 | 0.8283 / 0.4969 |
| This run at 80k, 8,192 | 0.7906 / 0.5873 | 0.8320 / 0.5211 | 0.8456 / 0.5084 |
| This run at 80k, 1,024 | 0.8000 / 0.5976 | 0.9108 / 0.5828 | 0.9372 / 0.5648 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 32,768 | 0.7608 / 0.5630 | 0.7671 / 0.4914 | 0.7782 / 0.4808 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 80k, 8,192 | 0.7623 / 0.5636 | 0.7749 / 0.4941 | 0.7976 / 0.4914 |
| red (window 8,192) at 80k, 8,192 | 0.7700 / 0.5738 | 0.8547 / 0.5426 | 0.8703 / 0.5285 |
| red (window 8,192) at 80k, 1,024 | 0.7817 / 0.5820 | 0.9032 / 0.5734 | 0.9185 / 0.5513 |
| run A (patch 16) at 80k, 32,768 | 0.8982 / 0.7175 | 0.7815 / 0.5086 | 0.8019 / 0.4980 |
| run A (patch 16) at 80k, 8,192 | 0.8972 / 0.7180 | 0.7876 / 0.5156 | 0.8088 / 0.5057 |
| run A (patch 16) at 80k, 1,024 | 0.9189 / 0.7382 | 0.9649 / 0.6064 | 0.9907 / 0.5873 |
| run C (w256, p16, block 64) at 80k, 32,768 | 0.7915 / 0.5944 | 0.7685 / 0.4951 | 0.7846 / 0.4836 |
| run C (w256, p16, block 64) at 80k, 8,192 | 0.7915 / 0.5943 | 0.7802 / 0.5033 | 0.8027 / 0.4957 |
| run C (w256, p16, block 64) at 80k, 1,024 | 0.8067 / 0.6079 | 0.9116 / 0.5823 | 0.9291 / 0.5597 |
