**40k stop** of `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 0; the flags of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 40k | Timestral 32k at 40k | 8k EMA-ramp run at 40k |
|---|---|---|---|
| 32,768 | 0.8888 / 0.6096 | n/a | n/a |
| 8,192 | 0.8902 / 0.6096 | 0.8039 / 0.5543 | 0.8269 / 0.5697 |
| 1,024 | 0.9275 / 0.6376 | n/a | 0.8632 / 0.5940 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 40k | GM-MASE | 0.8902 | 0.8039 | +0.0863 | worse |
| 8,192 | Timestral 32k at 40k | GM-CRPS | 0.6096 | 0.5543 | +0.0553 | worse |
| 8,192 | 8k EMA-ramp run at 40k | GM-MASE | 0.8902 | 0.8269 | +0.0633 | worse |
| 8,192 | 8k EMA-ramp run at 40k | GM-CRPS | 0.6096 | 0.5697 | +0.0399 | worse |
| 1,024 | 8k EMA-ramp run at 40k | GM-MASE | 0.9275 | 0.8632 | +0.0643 | worse |
| 1,024 | 8k EMA-ramp run at 40k | GM-CRPS | 0.6376 | 0.5940 | +0.0436 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9009 / 0.6695 | 0.8740 / 0.5526 | 0.8727 / 0.5261 |
| This run at 40k, 8,192 | 0.8960 / 0.6661 | 0.8801 / 0.5534 | 0.8851 / 0.5322 |
| This run at 40k, 1,024 | 0.9083 / 0.6761 | 0.9384 / 0.5981 | 0.9683 / 0.5828 |
| Timestral 32k at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| 8k EMA-ramp run at 40k, 8,192 | 0.8108 / 0.6040 | 0.8419 / 0.5343 | 0.8552 / 0.5213 |
| 8k EMA-ramp run at 40k, 1,024 | 0.8160 / 0.6089 | 0.9217 / 0.5871 | 0.9368 / 0.5631 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.9124): -0.0236, not above 0.0186.
