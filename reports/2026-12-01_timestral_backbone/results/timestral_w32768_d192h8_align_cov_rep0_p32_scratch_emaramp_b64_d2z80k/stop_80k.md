**80k stop** of `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 0; the flags of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 80k | Timestral 32k at 80k | 8k EMA-ramp run at 80k |
|---|---|---|---|
| 32,768 | 0.8798 / 0.6002 | 0.7712 / 0.5310 | n/a |
| 8,192 | 0.8791 / 0.6008 | 0.7801 / 0.5379 | 0.8323 / 0.5687 |
| 1,024 | 0.9146 / 0.6268 | n/a | 0.8589 / 0.5907 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | Timestral 32k at 80k | GM-MASE | 0.8798 | 0.7712 | +0.1086 | worse |
| 32,768 | Timestral 32k at 80k | GM-CRPS | 0.6002 | 0.5310 | +0.0692 | worse |
| 8,192 | Timestral 32k at 80k | GM-MASE | 0.8791 | 0.7801 | +0.0990 | worse |
| 8,192 | Timestral 32k at 80k | GM-CRPS | 0.6008 | 0.5379 | +0.0629 | worse |
| 8,192 | 8k EMA-ramp run at 80k | GM-MASE | 0.8791 | 0.8323 | +0.0468 | worse |
| 8,192 | 8k EMA-ramp run at 80k | GM-CRPS | 0.6008 | 0.5687 | +0.0321 | worse |
| 1,024 | 8k EMA-ramp run at 80k | GM-MASE | 0.9146 | 0.8589 | +0.0557 | worse |
| 1,024 | 8k EMA-ramp run at 80k | GM-CRPS | 0.6268 | 0.5907 | +0.0361 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8878 / 0.6529 | 0.8662 / 0.5477 | 0.8725 / 0.5275 |
| This run at 80k, 8,192 | 0.8816 / 0.6505 | 0.8711 / 0.5502 | 0.8806 / 0.5328 |
| This run at 80k, 1,024 | 0.8951 / 0.6639 | 0.9269 / 0.5910 | 0.9549 / 0.5716 |
| Timestral 32k at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| 8k EMA-ramp run at 80k, 8,192 | 0.8019 / 0.5980 | 0.8689 / 0.5408 | 0.8786 / 0.5244 |
| 8k EMA-ramp run at 80k, 1,024 | 0.8060 / 0.6020 | 0.9236 / 0.5899 | 0.9432 / 0.5628 |

The full-context GM-MASE at 80k minus the best earlier stop (40k, 0.8888): -0.0090, not above 0.0186.
