**20k stop** of `timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 20k | Timestral 32k at 20k | 8k EMA-ramp run at 20k |
|---|---|---|---|
| 32,768 | 0.9191 / 0.6271 | n/a | n/a |
| 8,192 | 0.9155 / 0.6247 | 0.8304 / 0.5648 | 0.8190 / 0.5654 |
| 1,024 | 0.9530 / 0.6555 | n/a | 0.8698 / 0.5997 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 20k | GM-MASE | 0.9155 | 0.8304 | +0.0851 | worse |
| 8,192 | Timestral 32k at 20k | GM-CRPS | 0.6247 | 0.5648 | +0.0599 | worse |
| 8,192 | 8k EMA-ramp run at 20k | GM-MASE | 0.9155 | 0.8190 | +0.0965 | worse |
| 8,192 | 8k EMA-ramp run at 20k | GM-CRPS | 0.6247 | 0.5654 | +0.0593 | worse |
| 1,024 | 8k EMA-ramp run at 20k | GM-MASE | 0.9530 | 0.8698 | +0.0832 | worse |
| 1,024 | 8k EMA-ramp run at 20k | GM-CRPS | 0.6555 | 0.5997 | +0.0558 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.9255 / 0.6833 | 0.9076 / 0.5753 | 0.9138 / 0.5461 |
| This run at 20k, 8,192 | 0.9191 / 0.6806 | 0.9057 / 0.5709 | 0.9159 / 0.5461 |
| This run at 20k, 1,024 | 0.9315 / 0.6925 | 0.9565 / 0.6114 | 1.0082 / 0.6085 |
| Timestral 32k at 20k, 8,192 | 0.8275 / 0.6078 | 0.8260 / 0.5189 | 0.8426 / 0.5071 |
| 8k EMA-ramp run at 20k, 8,192 | 0.8047 / 0.5988 | 0.8296 / 0.5320 | 0.8466 / 0.5169 |
| 8k EMA-ramp run at 20k, 1,024 | 0.8255 / 0.6166 | 0.9194 / 0.5874 | 0.9437 / 0.5691 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.9571): -0.0380, not above 0.0186.
