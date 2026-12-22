**60k stop** of `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 0; the flags of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 60k | Timestral 32k at 60k | 8k EMA-ramp run at 60k |
|---|---|---|---|
| 32,768 | 0.8945 / 0.6140 | n/a | n/a |
| 8,192 | 0.8939 / 0.6139 | 0.7875 / 0.5424 | 0.8256 / 0.5659 |
| 1,024 | 0.9285 / 0.6431 | n/a | 0.8566 / 0.5895 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 60k | GM-MASE | 0.8939 | 0.7875 | +0.1064 | worse |
| 8,192 | Timestral 32k at 60k | GM-CRPS | 0.6139 | 0.5424 | +0.0715 | worse |
| 8,192 | 8k EMA-ramp run at 60k | GM-MASE | 0.8939 | 0.8256 | +0.0683 | worse |
| 8,192 | 8k EMA-ramp run at 60k | GM-CRPS | 0.6139 | 0.5659 | +0.0480 | worse |
| 1,024 | 8k EMA-ramp run at 60k | GM-MASE | 0.9285 | 0.8566 | +0.0719 | worse |
| 1,024 | 8k EMA-ramp run at 60k | GM-CRPS | 0.6431 | 0.5895 | +0.0536 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.9082 / 0.6742 | 0.8745 / 0.5531 | 0.8795 / 0.5334 |
| This run at 60k, 8,192 | 0.9024 / 0.6717 | 0.8791 / 0.5545 | 0.8864 / 0.5371 |
| This run at 60k, 1,024 | 0.9123 / 0.6868 | 0.9380 / 0.5981 | 0.9623 / 0.5820 |
| Timestral 32k at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| 8k EMA-ramp run at 60k, 8,192 | 0.7974 / 0.5945 | 0.8590 / 0.5419 | 0.8690 / 0.5194 |
| 8k EMA-ramp run at 60k, 1,024 | 0.8058 / 0.6002 | 0.9235 / 0.5927 | 0.9326 / 0.5595 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.8888): +0.0057, not above 0.0186.
