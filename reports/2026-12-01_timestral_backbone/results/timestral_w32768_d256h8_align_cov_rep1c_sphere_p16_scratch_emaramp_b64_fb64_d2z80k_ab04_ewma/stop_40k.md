**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab04_ewma`: row 4 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--norm ewma`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 4 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.8885 / 0.6283 | 0.7877 / 0.5478 |
| 8,192 | 0.8886 / 0.6289 | 0.7944 / 0.5522 |
| 1,024 | 0.9259 / 0.6506 | 0.8685 / 0.5960 |

Row 4 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8885 | 0.7877 | +0.1008 | worse |
| 32,768 | GM-CRPS | 0.6283 | 0.5478 | +0.0805 | worse |
| 8,192 | GM-MASE | 0.8886 | 0.7944 | +0.0942 | worse |
| 8,192 | GM-CRPS | 0.6289 | 0.5522 | +0.0767 | worse |
| 1,024 | GM-MASE | 0.9259 | 0.8685 | +0.0574 | worse |
| 1,024 | GM-CRPS | 0.6506 | 0.5960 | +0.0546 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 4 at 40k, 32,768 | 0.8547 / 0.6457 | 0.9555 / 0.6395 | 0.9143 / 0.5748 |
| Row 4 at 40k, 8,192 | 0.8547 / 0.6463 | 0.9558 / 0.6401 | 0.9147 / 0.5754 |
| Row 4 at 40k, 1,024 | 0.8724 / 0.6597 | 1.0162 / 0.6690 | 0.9860 / 0.6103 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 4: 10k 0.9071 / 0.6375.
