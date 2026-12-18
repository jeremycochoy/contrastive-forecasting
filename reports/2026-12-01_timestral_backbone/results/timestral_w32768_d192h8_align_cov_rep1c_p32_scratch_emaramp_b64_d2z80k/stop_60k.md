**60k stop** of `timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 60k | Timestral 32k at 60k | 8k EMA-ramp run at 60k |
|---|---|---|---|
| 32,768 | 0.8835 / 0.6047 | n/a | n/a |
| 8,192 | 0.8874 / 0.6080 | 0.7875 / 0.5424 | 0.8312 / 0.5975 |
| 1,024 | 0.9197 / 0.6299 | n/a | 0.8641 / 0.6196 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 60k | GM-MASE | 0.8874 | 0.7875 | +0.0999 | worse |
| 8,192 | Timestral 32k at 60k | GM-CRPS | 0.6080 | 0.5424 | +0.0656 | worse |
| 8,192 | 8k EMA-ramp run at 60k | GM-MASE | 0.8874 | 0.8312 | +0.0562 | worse |
| 8,192 | 8k EMA-ramp run at 60k | GM-CRPS | 0.6080 | 0.5975 | +0.0105 | within noise |
| 1,024 | 8k EMA-ramp run at 60k | GM-MASE | 0.9197 | 0.8641 | +0.0556 | worse |
| 1,024 | 8k EMA-ramp run at 60k | GM-CRPS | 0.6299 | 0.6196 | +0.0103 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.8993 / 0.6632 | 0.8609 / 0.5486 | 0.8656 / 0.5235 |
| This run at 60k, 8,192 | 0.8959 / 0.6621 | 0.8713 / 0.5545 | 0.8816 / 0.5333 |
| This run at 60k, 1,024 | 0.8974 / 0.6648 | 0.9391 / 0.5957 | 0.9605 / 0.5782 |
| Timestral 32k at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| 8k EMA-ramp run at 60k, 8,192 | 0.8044 / 0.6449 | 0.8607 / 0.5494 | 0.8745 / 0.5319 |
| 8k EMA-ramp run at 60k, 1,024 | 0.8162 / 0.6522 | 0.9232 / 0.5928 | 0.9390 / 0.5664 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.8831): +0.0004, not above 0.0186.
