**40k stop** of `timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 40k | Timestral 32k at 40k | 8k EMA-ramp run at 40k |
|---|---|---|---|
| 32,768 | 0.8831 / 0.6091 | n/a | n/a |
| 8,192 | 0.8863 / 0.6111 | 0.8039 / 0.5543 | 0.8301 / 0.5705 |
| 1,024 | 0.9227 / 0.6365 | n/a | 0.8640 / 0.5977 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 40k | GM-MASE | 0.8863 | 0.8039 | +0.0824 | worse |
| 8,192 | Timestral 32k at 40k | GM-CRPS | 0.6111 | 0.5543 | +0.0568 | worse |
| 8,192 | 8k EMA-ramp run at 40k | GM-MASE | 0.8863 | 0.8301 | +0.0562 | worse |
| 8,192 | 8k EMA-ramp run at 40k | GM-CRPS | 0.6111 | 0.5705 | +0.0406 | worse |
| 1,024 | 8k EMA-ramp run at 40k | GM-MASE | 0.9227 | 0.8640 | +0.0587 | worse |
| 1,024 | 8k EMA-ramp run at 40k | GM-CRPS | 0.6365 | 0.5977 | +0.0388 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8872 / 0.6631 | 0.8771 / 0.5570 | 0.8784 / 0.5332 |
| This run at 40k, 8,192 | 0.8834 / 0.6613 | 0.8871 / 0.5608 | 0.8932 / 0.5415 |
| This run at 40k, 1,024 | 0.8961 / 0.6700 | 0.9437 / 0.5997 | 0.9743 / 0.5905 |
| Timestral 32k at 40k, 8,192 | 0.8044 / 0.5970 | 0.7906 / 0.5064 | 0.8163 / 0.4995 |
| 8k EMA-ramp run at 40k, 8,192 | 0.8055 / 0.6055 | 0.8535 / 0.5333 | 0.8738 / 0.5221 |
| 8k EMA-ramp run at 40k, 1,024 | 0.8146 / 0.6122 | 0.9207 / 0.5898 | 0.9456 / 0.5687 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.9191): -0.0360, not above 0.0186.
