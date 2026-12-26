**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab02_nocrossfade`: row 2 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--crossfade-ratio 0`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 2 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.8098 / 0.5539 | 0.7877 / 0.5478 |
| 8,192 | 0.8173 / 0.5591 | 0.7944 / 0.5522 |
| 1,024 | 0.8690 / 0.5969 | 0.8685 / 0.5960 |

Row 2 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8098 | 0.7877 | +0.0221 | worse |
| 32,768 | GM-CRPS | 0.5539 | 0.5478 | +0.0061 | within noise |
| 8,192 | GM-MASE | 0.8173 | 0.7944 | +0.0229 | worse |
| 8,192 | GM-CRPS | 0.5591 | 0.5522 | +0.0069 | within noise |
| 1,024 | GM-MASE | 0.8690 | 0.8685 | +0.0005 | within noise |
| 1,024 | GM-CRPS | 0.5969 | 0.5960 | +0.0009 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 2 at 40k, 32,768 | 0.8025 / 0.5940 | 0.8192 / 0.5176 | 0.8196 / 0.4935 |
| Row 2 at 40k, 8,192 | 0.8023 / 0.5935 | 0.8326 / 0.5259 | 0.8420 / 0.5082 |
| Row 2 at 40k, 1,024 | 0.8181 / 0.6078 | 0.9325 / 0.5944 | 0.9484 / 0.5716 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 2: 10k 0.8461 / 0.5770.
