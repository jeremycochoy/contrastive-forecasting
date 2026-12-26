**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC5_noema`: row C5 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C5 at 80k | blue with the sphere at 80k |
|---|---|---|
| 32,768 | 1.6978 / 1.1660 | 0.7728 / 0.5368 |
| 8,192 | 1.6094 / 1.1175 | 0.7793 / 0.5419 |
| 1,024 | 1.5246 / 1.0456 | 0.8579 / 0.5916 |

Row C5 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.6978 | 0.7728 | +0.9250 | worse |
| 32,768 | GM-CRPS | 1.1660 | 0.5368 | +0.6292 | worse |
| 8,192 | GM-MASE | 1.6094 | 0.7793 | +0.8301 | worse |
| 8,192 | GM-CRPS | 1.1175 | 0.5419 | +0.5756 | worse |
| 1,024 | GM-MASE | 1.5246 | 0.8579 | +0.6667 | worse |
| 1,024 | GM-CRPS | 1.0456 | 0.5916 | +0.4540 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C5 at 80k, 32,768 | 1.7654 / 1.3119 | 1.6426 / 1.0478 | 1.5841 / 0.9527 |
| Row C5 at 80k, 8,192 | 1.6998 / 1.2733 | 1.5211 / 0.9867 | 1.4755 / 0.8992 |
| Row C5 at 80k, 1,024 | 1.6095 / 1.1877 | 1.4265 / 0.9111 | 1.4136 / 0.8597 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C5: 10k 1.3521 / 0.9250, 40k 1.7908 / 1.2057.
