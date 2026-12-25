**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC4_nosphere`: row C4 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--latent-sphere false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C4 at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 0.7915 / 0.5595 | 0.7925 / 0.5469 |
| 8,192 | 0.7956 / 0.5620 | 0.7976 / 0.5494 |
| 1,024 | 0.8754 / 0.6077 | 0.8851 / 0.6006 |

Row C4 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7915 | 0.7925 | -0.0010 | within noise |
| 32,768 | GM-CRPS | 0.5595 | 0.5469 | +0.0126 | worse |
| 8,192 | GM-MASE | 0.7956 | 0.7976 | -0.0020 | within noise |
| 8,192 | GM-CRPS | 0.5620 | 0.5494 | +0.0126 | worse |
| 1,024 | GM-MASE | 0.8754 | 0.8851 | -0.0097 | within noise |
| 1,024 | GM-CRPS | 0.6077 | 0.6006 | +0.0071 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C4 at 20k, 32,768 | 0.8098 / 0.6176 | 0.7620 / 0.4989 | 0.7745 / 0.4845 |
| Row C4 at 20k, 8,192 | 0.8068 / 0.6162 | 0.7689 / 0.5013 | 0.7935 / 0.4952 |
| Row C4 at 20k, 1,024 | 0.8382 / 0.6362 | 0.9242 / 0.5851 | 0.9289 / 0.5597 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C4: 10k 0.8387 / 0.5714, 40k 0.7844 / 0.5482, 80k 0.7767 / 0.5453.
