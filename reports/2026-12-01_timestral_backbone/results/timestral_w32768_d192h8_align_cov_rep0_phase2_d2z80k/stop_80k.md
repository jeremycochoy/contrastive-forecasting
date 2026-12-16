**80k stop** of `timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k` (phase 2: window 32,768, batch 64, from the `_r4_80k` save of stage one, D2Z over 80,000 steps). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | Phase 2 at 80k | Stage one at 80k | Timestral 8k at 80k | Timestral 32k at 80k |
|---|---|---|---|---|
| 32,768 | 0.8939 / 0.6796 | n/a | n/a | 0.7712 / 0.5310 |
| 8,192 | 0.8906 / 0.6826 | 0.8370 / 0.5653 | 0.8068 / 0.5416 | 0.7801 / 0.5379 |
| 1,024 | 0.9385 / 0.7073 | 0.8671 / 0.5884 | n/a | n/a |

Phase 2 minus stage one at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Phase 2 | Stage one | Diff | Verdict |
|---|---|---|---|---|---|
| 8,192 | GM-MASE | 0.8906 | 0.8370 | +0.0536 | worse |
| 8,192 | GM-CRPS | 0.6826 | 0.5653 | +0.1173 | worse |
| 1,024 | GM-MASE | 0.9385 | 0.8671 | +0.0714 | worse |
| 1,024 | GM-CRPS | 0.7073 | 0.5884 | +0.1189 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Phase 2, 32,768 | 0.9031 / 0.7857 | 0.8698 / 0.5708 | 0.8945 / 0.5533 |
| Phase 2, 8,192 | 0.8969 / 0.7882 | 0.8724 / 0.5745 | 0.8925 / 0.5564 |
| Phase 2, 1,024 | 0.9084 / 0.7932 | 0.9678 / 0.6183 | 0.9910 / 0.5993 |
| Stage one, 8,192 | 0.8080 / 0.5910 | 0.8730 / 0.5415 | 0.8803 / 0.5254 |
| Stage one, 1,024 | 0.8209 / 0.5986 | 0.9198 / 0.5847 | 0.9433 / 0.5661 |
| Timestral 8k, 8,192 | 0.7719 / 0.5678 | 0.8456 / 0.5119 | 0.8640 / 0.5065 |
| Timestral 32k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| Timestral 32k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |

The 2 configurations with the largest CRPS ratio (phase 2 over stage one) at the context of 8,192:

| Configuration | CRPS, phase 2 | CRPS, stage one | Ratio | MASE, phase 2 | MASE, stage one |
|---|---|---|---|---|---|
| car_parts/M/short | 1023 | 0.9978 | 1.03e+03 | 0.9372 | 0.8991 |
| m4_monthly/M/short | 0.6481 | 0.1007 | 6.44 | 1.621 | 1.088 |

Phase 2 minus stage one over the other 95 configurations:

| Context | GM-MASE | GM-CRPS |
|---|---|---|
| 8,192 | +0.0506 | +0.0591 |
| 1,024 | +0.0687 | +0.0587 |

4 of these 4 differences are above their noise thresholds.
