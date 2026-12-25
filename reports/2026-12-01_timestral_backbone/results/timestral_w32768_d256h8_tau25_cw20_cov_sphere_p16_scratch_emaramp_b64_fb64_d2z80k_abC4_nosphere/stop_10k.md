**10k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC4_nosphere`: row C4 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--latent-sphere false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C4 at 10k | blue with the sphere at 10k |
|---|---|---|
| 32,768 | 0.8387 / 0.5714 | 0.8299 / 0.5770 |
| 8,192 | 0.8397 / 0.5724 | 0.8299 / 0.5765 |
| 1,024 | 0.9060 / 0.6168 | 0.9117 / 0.6300 |

Row C4 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8387 | 0.8299 | +0.0088 | within noise |
| 32,768 | GM-CRPS | 0.5714 | 0.5770 | -0.0056 | within noise |
| 8,192 | GM-MASE | 0.8397 | 0.8299 | +0.0098 | within noise |
| 8,192 | GM-CRPS | 0.5724 | 0.5765 | -0.0041 | within noise |
| 1,024 | GM-MASE | 0.9060 | 0.9117 | -0.0057 | within noise |
| 1,024 | GM-CRPS | 0.6168 | 0.6300 | -0.0132 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C4 at 10k, 32,768 | 0.8538 / 0.6277 | 0.8143 / 0.5128 | 0.8247 / 0.4978 |
| Row C4 at 10k, 8,192 | 0.8487 / 0.6249 | 0.8189 / 0.5162 | 0.8370 / 0.5044 |
| Row C4 at 10k, 1,024 | 0.8721 / 0.6427 | 0.9500 / 0.5976 | 0.9548 / 0.5715 |
| blue with the sphere at 10k, 32,768 | 0.8550 / 0.6410 | 0.7918 / 0.5089 | 0.8044 / 0.4965 |
| blue with the sphere at 10k, 8,192 | 0.8499 / 0.6378 | 0.7954 / 0.5100 | 0.8138 / 0.5002 |
| blue with the sphere at 10k, 1,024 | 0.8797 / 0.6600 | 0.9491 / 0.6017 | 0.9614 / 0.5841 |
