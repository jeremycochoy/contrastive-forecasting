**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab08_noconv`: row 8 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--conv-kernel 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 8 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.8017 / 0.5542 | 0.7877 / 0.5478 |
| 8,192 | 0.8093 / 0.5602 | 0.7944 / 0.5522 |
| 1,024 | 0.8743 / 0.6029 | 0.8685 / 0.5960 |

Row 8 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8017 | 0.7877 | +0.0140 | within noise |
| 32,768 | GM-CRPS | 0.5542 | 0.5478 | +0.0064 | within noise |
| 8,192 | GM-MASE | 0.8093 | 0.7944 | +0.0149 | within noise |
| 8,192 | GM-CRPS | 0.5602 | 0.5522 | +0.0080 | within noise |
| 1,024 | GM-MASE | 0.8743 | 0.8685 | +0.0058 | within noise |
| 1,024 | GM-CRPS | 0.6029 | 0.5960 | +0.0069 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 8 at 40k, 32,768 | 0.8143 / 0.6087 | 0.7833 / 0.4986 | 0.7877 / 0.4817 |
| Row 8 at 40k, 8,192 | 0.8104 / 0.6071 | 0.7995 / 0.5097 | 0.8163 / 0.4986 |
| Row 8 at 40k, 1,024 | 0.8348 / 0.6245 | 0.9240 / 0.5893 | 0.9339 / 0.5628 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 8: 10k 0.8413 / 0.5699.
