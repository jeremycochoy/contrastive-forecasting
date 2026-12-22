**10k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab03_nomixup`: row 3 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--mixup-p 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 3 at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8513 / 0.5756 | 0.8531 / 0.5836 |
| 8,192 | 0.8535 / 0.5766 | 0.8543 / 0.5841 |
| 1,024 | 0.9212 / 0.6231 | 0.9068 / 0.6173 |

Row 3 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8513 | 0.8531 | -0.0018 | within noise |
| 32,768 | GM-CRPS | 0.5756 | 0.5836 | -0.0080 | within noise |
| 8,192 | GM-MASE | 0.8535 | 0.8543 | -0.0008 | within noise |
| 8,192 | GM-CRPS | 0.5766 | 0.5841 | -0.0075 | within noise |
| 1,024 | GM-MASE | 0.9212 | 0.9068 | +0.0144 | within noise |
| 1,024 | GM-CRPS | 0.6231 | 0.6173 | +0.0058 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 3 at 10k, 32,768 | 0.8654 / 0.6278 | 0.8264 / 0.5207 | 0.8400 / 0.5071 |
| Row 3 at 10k, 8,192 | 0.8606 / 0.6253 | 0.8322 / 0.5227 | 0.8565 / 0.5142 |
| Row 3 at 10k, 1,024 | 0.8886 / 0.6428 | 0.9498 / 0.6033 | 0.9818 / 0.5931 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
