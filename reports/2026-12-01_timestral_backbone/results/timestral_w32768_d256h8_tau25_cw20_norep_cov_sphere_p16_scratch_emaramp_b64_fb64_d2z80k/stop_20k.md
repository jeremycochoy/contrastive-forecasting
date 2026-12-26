**20k stop** of `timestral_w32768_d256h8_tau25_cw20_norep_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`: [BN] (an extra head job of the shared queue), the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--representation-pair false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | [BN] at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 0.8074 / 0.5536 | 0.7925 / 0.5469 |
| 8,192 | 0.8127 / 0.5552 | 0.7976 / 0.5494 |
| 1,024 | 0.8656 / 0.5874 | 0.8851 / 0.6006 |

[BN] minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8074 | 0.7925 | +0.0149 | within noise |
| 32,768 | GM-CRPS | 0.5536 | 0.5469 | +0.0067 | within noise |
| 8,192 | GM-MASE | 0.8127 | 0.7976 | +0.0151 | within noise |
| 8,192 | GM-CRPS | 0.5552 | 0.5494 | +0.0058 | within noise |
| 1,024 | GM-MASE | 0.8656 | 0.8851 | -0.0195 | better |
| 1,024 | GM-CRPS | 0.5874 | 0.6006 | -0.0132 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [BN] at 20k, 32,768 | 0.8060 / 0.5917 | 0.8037 / 0.5161 | 0.8146 / 0.4991 |
| [BN] at 20k, 8,192 | 0.8043 / 0.5890 | 0.8151 / 0.5198 | 0.8327 / 0.5079 |
| [BN] at 20k, 1,024 | 0.8228 / 0.6012 | 0.9134 / 0.5798 | 0.9366 / 0.5598 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of [BN]: 10k 0.8580 / 0.5922, 40k 0.7834 / 0.5466, 80k 0.7714 / 0.5359.
