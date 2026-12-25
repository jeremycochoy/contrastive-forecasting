**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC6_nosigreg`: row C6 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C6 at 80k | blue with the sphere at 80k |
|---|---|---|
| 32,768 | 0.7873 / 0.5449 | 0.7728 / 0.5368 |
| 8,192 | 0.7936 / 0.5484 | 0.7793 / 0.5419 |
| 1,024 | 0.8533 / 0.5844 | 0.8579 / 0.5916 |

Row C6 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7873 | 0.7728 | +0.0145 | within noise |
| 32,768 | GM-CRPS | 0.5449 | 0.5368 | +0.0081 | within noise |
| 8,192 | GM-MASE | 0.7936 | 0.7793 | +0.0143 | within noise |
| 8,192 | GM-CRPS | 0.5484 | 0.5419 | +0.0065 | within noise |
| 1,024 | GM-MASE | 0.8533 | 0.8579 | -0.0046 | within noise |
| 1,024 | GM-CRPS | 0.5844 | 0.5916 | -0.0072 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C6 at 80k, 32,768 | 0.7918 / 0.5866 | 0.7745 / 0.5013 | 0.7885 / 0.4884 |
| Row C6 at 80k, 8,192 | 0.7909 / 0.5862 | 0.7880 / 0.5074 | 0.8063 / 0.4977 |
| Row C6 at 80k, 1,024 | 0.8074 / 0.5986 | 0.9104 / 0.5755 | 0.9247 / 0.5573 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C6: 10k 0.8637 / 0.6030, 40k 0.8014 / 0.5540.
