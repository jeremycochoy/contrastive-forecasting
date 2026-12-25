**80k stop** of `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_abC4_nosphere`: row C4 of the ablation, the FLAGS of blue with the sphere `timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--latent-sphere false`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of f2c21236 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | Row C4 at 80k | blue with the sphere at 80k |
|---|---|---|
| 32,768 | 0.7767 / 0.5453 | 0.7728 / 0.5368 |
| 8,192 | 0.7820 / 0.5500 | 0.7793 / 0.5419 |
| 1,024 | 0.8614 / 0.5971 | 0.8579 / 0.5916 |

Row C4 minus blue with the sphere at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.7767 | 0.7728 | +0.0039 | within noise |
| 32,768 | GM-CRPS | 0.5453 | 0.5368 | +0.0085 | within noise |
| 8,192 | GM-MASE | 0.7820 | 0.7793 | +0.0027 | within noise |
| 8,192 | GM-CRPS | 0.5500 | 0.5419 | +0.0081 | within noise |
| 1,024 | GM-MASE | 0.8614 | 0.8579 | +0.0035 | within noise |
| 1,024 | GM-CRPS | 0.5971 | 0.5916 | +0.0055 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Row C4 at 80k, 32,768 | 0.7921 / 0.5992 | 0.7491 / 0.4855 | 0.7647 / 0.4783 |
| Row C4 at 80k, 8,192 | 0.7898 / 0.5992 | 0.7594 / 0.4924 | 0.7846 / 0.4906 |
| Row C4 at 80k, 1,024 | 0.8198 / 0.6203 | 0.9132 / 0.5790 | 0.9251 / 0.5571 |
| blue with the sphere at 80k, 32,768 | 0.7835 / 0.5790 | 0.7545 / 0.4921 | 0.7638 / 0.4802 |
| blue with the sphere at 80k, 8,192 | 0.7828 / 0.5793 | 0.7641 / 0.4991 | 0.7856 / 0.4939 |
| blue with the sphere at 80k, 1,024 | 0.8125 / 0.6004 | 0.9128 / 0.5805 | 0.9298 / 0.5801 |

The full-context GM-MASE / GM-CRPS of the other scored stops of Row C4: 10k 0.8387 / 0.5714, 40k 0.7844 / 0.5482.
