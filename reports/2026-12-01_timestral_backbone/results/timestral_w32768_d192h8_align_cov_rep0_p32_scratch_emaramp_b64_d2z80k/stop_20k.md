**20k stop** of `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 0; the flags of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 20k | Timestral 32k at 20k | 8k EMA-ramp run at 20k |
|---|---|---|---|
| 32,768 | 0.9124 / 0.6238 | n/a | n/a |
| 8,192 | 0.9086 / 0.6216 | 0.8304 / 0.5648 | 0.8302 / 0.5783 |
| 1,024 | 0.9446 / 0.6522 | n/a | 0.8609 / 0.6089 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 20k | GM-MASE | 0.9086 | 0.8304 | +0.0782 | worse |
| 8,192 | Timestral 32k at 20k | GM-CRPS | 0.6216 | 0.5648 | +0.0568 | worse |
| 8,192 | 8k EMA-ramp run at 20k | GM-MASE | 0.9086 | 0.8302 | +0.0784 | worse |
| 8,192 | 8k EMA-ramp run at 20k | GM-CRPS | 0.6216 | 0.5783 | +0.0433 | worse |
| 1,024 | 8k EMA-ramp run at 20k | GM-MASE | 0.9446 | 0.8609 | +0.0837 | worse |
| 1,024 | 8k EMA-ramp run at 20k | GM-CRPS | 0.6522 | 0.6089 | +0.0433 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.9232 / 0.6875 | 0.9009 / 0.5642 | 0.8960 / 0.5346 |
| This run at 20k, 8,192 | 0.9155 / 0.6849 | 0.8988 / 0.5605 | 0.9004 / 0.5348 |
| This run at 20k, 1,024 | 0.9303 / 0.6976 | 0.9488 / 0.6026 | 0.9788 / 0.5917 |
| Timestral 32k at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| 8k EMA-ramp run at 20k, 8,192 | 0.8115 / 0.6284 | 0.8477 / 0.5231 | 0.8630 / 0.5143 |
| 8k EMA-ramp run at 20k, 1,024 | 0.8249 / 0.6436 | 0.9003 / 0.5764 | 0.9206 / 0.5562 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.9604): -0.0480, not above 0.0186.
