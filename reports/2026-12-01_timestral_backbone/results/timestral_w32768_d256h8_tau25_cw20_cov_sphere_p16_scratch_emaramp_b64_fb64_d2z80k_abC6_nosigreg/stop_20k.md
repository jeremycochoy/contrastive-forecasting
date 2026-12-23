**20k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC6_nosigreg`: row C6 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--sigreg-e 0 --sigreg-h 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C6 at 20k | blue with the sphere at 20k |
|---|---|---|
| 32,768 | 0.8301 / 0.5778 | 0.7925 / 0.5469 |
| 8,192 | 0.8321 / 0.5796 | 0.7976 / 0.5494 |
| 1,024 | 0.8898 / 0.6202 | 0.8851 / 0.6006 |

Row C6 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8301 | 0.7925 | +0.0376 | worse |
| 32,768 | GM-CRPS | 0.5778 | 0.5469 | +0.0309 | worse |
| 8,192 | GM-MASE | 0.8321 | 0.7976 | +0.0345 | worse |
| 8,192 | GM-CRPS | 0.5796 | 0.5494 | +0.0302 | worse |
| 1,024 | GM-MASE | 0.8898 | 0.8851 | +0.0047 | within noise |
| 1,024 | GM-CRPS | 0.6202 | 0.6006 | +0.0196 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C6 at 20k, 32,768 | 0.8375 / 0.6396 | 0.8151 / 0.5150 | 0.8258 / 0.4968 |
| Row C6 at 20k, 8,192 | 0.8329 / 0.6367 | 0.8212 / 0.5181 | 0.8411 / 0.5069 |
| Row C6 at 20k, 1,024 | 0.8527 / 0.6495 | 0.9254 / 0.5899 | 0.9566 / 0.5781 |
| blue with the sphere at 20k, 32,768 | 0.8143 / 0.5957 | 0.7563 / 0.4940 | 0.7734 / 0.4839 |
| blue with the sphere at 20k, 8,192 | 0.8130 / 0.5944 | 0.7650 / 0.4972 | 0.7911 / 0.4941 |
| blue with the sphere at 20k, 1,024 | 0.8492 / 0.6176 | 0.9296 / 0.5907 | 0.9390 / 0.5678 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C6: 10k 0.8637 / 0.6030, 40k 0.8014 / 0.5540, 80k 0.7873 / 0.5449.
