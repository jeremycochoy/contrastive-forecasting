**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01`: row 10 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--dropout 0.1`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of df669ea0 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 10 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.8188 / 0.5526 | 0.7877 / 0.5478 |
| 8,192 | 0.8240 / 0.5573 | 0.7944 / 0.5522 |
| 1,024 | 0.8820 / 0.6021 | 0.8685 / 0.5960 |

Row 10 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8188 | 0.7877 | +0.0311 | worse |
| 32,768 | GM-CRPS | 0.5526 | 0.5478 | +0.0048 | within noise |
| 8,192 | GM-MASE | 0.8240 | 0.7944 | +0.0296 | worse |
| 8,192 | GM-CRPS | 0.5573 | 0.5522 | +0.0051 | within noise |
| 1,024 | GM-MASE | 0.8820 | 0.8685 | +0.0135 | within noise |
| 1,024 | GM-CRPS | 0.6021 | 0.5960 | +0.0061 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 10 at 40k, 32,768 | 0.8162 / 0.5960 | 0.8173 / 0.5079 | 0.8269 / 0.4935 |
| Row 10 at 40k, 8,192 | 0.8112 / 0.5930 | 0.8307 / 0.5174 | 0.8517 / 0.5102 |
| Row 10 at 40k, 1,024 | 0.8295 / 0.6095 | 0.9434 / 0.6005 | 0.9687 / 0.5848 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 10: 10k 0.8338 / 0.5675.
