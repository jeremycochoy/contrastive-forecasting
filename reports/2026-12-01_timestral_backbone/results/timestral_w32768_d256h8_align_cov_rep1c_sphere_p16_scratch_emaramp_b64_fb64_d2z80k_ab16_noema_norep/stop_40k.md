**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab16_noema_norep`: row 16 of the ablation, the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--ema-tau 0 --rep-weight 0` (and no `--rep-positive`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row 16 at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 1.7496 / 1.1828 | 0.7877 / 0.5478 |
| 8,192 | 1.6686 / 1.1364 | 0.7944 / 0.5522 |
| 1,024 | 1.5631 / 1.0571 | 0.8685 / 0.5960 |

Row 16 minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 1.7496 | 0.7877 | +0.9619 | worse |
| 32,768 | GM-CRPS | 1.1828 | 0.5478 | +0.6350 | worse |
| 8,192 | GM-MASE | 1.6686 | 0.7944 | +0.8742 | worse |
| 8,192 | GM-CRPS | 1.1364 | 0.5522 | +0.5842 | worse |
| 1,024 | GM-MASE | 1.5631 | 0.8685 | +0.6946 | worse |
| 1,024 | GM-CRPS | 1.0571 | 0.5960 | +0.4611 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row 16 at 40k, 32,768 | 1.8044 / 1.3189 | 1.7050 / 1.0764 | 1.6560 / 0.9772 |
| Row 16 at 40k, 8,192 | 1.7478 / 1.2827 | 1.5930 / 1.0174 | 1.5480 / 0.9242 |
| Row 16 at 40k, 1,024 | 1.6461 / 1.1954 | 1.4669 / 0.9278 | 1.4546 / 0.8728 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row 16: 10k 1.2704 / 0.8798.
