**80k stop** of `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`: [BN] (an extra head job of the shared queue), the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--representation-pair false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | [BN] at 80k | blue with the sphere at 80k |
|---|---|---|
| 32,768 | 0.7714 / 0.5359 | 0.7728 / 0.5368 |
| 8,192 | 0.7796 / 0.5433 | 0.7793 / 0.5419 |
| 1,024 | 0.8418 / 0.5796 | 0.8579 / 0.5916 |

[BN] minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7714 | 0.7728 | -0.0014 | within noise |
| 32,768 | GM-CRPS | 0.5359 | 0.5368 | -0.0009 | within noise |
| 8,192 | GM-MASE | 0.7796 | 0.7793 | +0.0003 | within noise |
| 8,192 | GM-CRPS | 0.5433 | 0.5419 | +0.0014 | within noise |
| 1,024 | GM-MASE | 0.8418 | 0.8579 | -0.0161 | within noise |
| 1,024 | GM-CRPS | 0.5796 | 0.5916 | -0.0120 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [BN] at 80k, 32,768 | 0.7719 / 0.5737 | 0.7646 / 0.4970 | 0.7769 / 0.4833 |
| [BN] at 80k, 8,192 | 0.7725 / 0.5754 | 0.7796 / 0.5084 | 0.7985 / 0.4993 |
| [BN] at 80k, 1,024 | 0.7886 / 0.5846 | 0.9111 / 0.5876 | 0.9227 / 0.5591 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [BN]: 10k 0.8580 / 0.5922, 40k 0.7834 / 0.5466.
