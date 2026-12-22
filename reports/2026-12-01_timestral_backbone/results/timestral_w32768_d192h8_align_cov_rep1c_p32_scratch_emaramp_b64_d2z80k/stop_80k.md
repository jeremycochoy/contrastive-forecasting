**80k stop** of `timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 80k | Timestral 32k at 80k | 8k EMA-ramp run at 80k |
|---|---|---|---|
| 32,768 | 0.8763 / 0.6015 | 0.7712 / 0.5310 | n/a |
| 8,192 | 0.8791 / 0.6033 | 0.7801 / 0.5379 | 0.8423 / 0.5853 |
| 1,024 | 0.9080 / 0.6220 | n/a | 0.8575 / 0.5907 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | Timestral 32k at 80k | GM-MASE | 0.8763 | 0.7712 | +0.1051 | worse |
| 32,768 | Timestral 32k at 80k | GM-CRPS | 0.6015 | 0.5310 | +0.0705 | worse |
| 8,192 | Timestral 32k at 80k | GM-MASE | 0.8791 | 0.7801 | +0.0990 | worse |
| 8,192 | Timestral 32k at 80k | GM-CRPS | 0.6033 | 0.5379 | +0.0654 | worse |
| 8,192 | 8k EMA-ramp run at 80k | GM-MASE | 0.8791 | 0.8423 | +0.0368 | worse |
| 8,192 | 8k EMA-ramp run at 80k | GM-CRPS | 0.6033 | 0.5853 | +0.0180 | worse |
| 1,024 | 8k EMA-ramp run at 80k | GM-MASE | 0.9080 | 0.8575 | +0.0505 | worse |
| 1,024 | 8k EMA-ramp run at 80k | GM-CRPS | 0.6220 | 0.5907 | +0.0313 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.8817 / 0.6548 | 0.8708 / 0.5522 | 0.8679 / 0.5247 |
| This run at 80k, 8,192 | 0.8783 / 0.6533 | 0.8775 / 0.5554 | 0.8829 / 0.5320 |
| This run at 80k, 1,024 | 0.8851 / 0.6586 | 0.9258 / 0.5877 | 0.9521 / 0.5668 |
| Timestral 32k at 80k, 32,768 | 0.7735 / 0.5710 | 0.7555 / 0.4830 | 0.7811 / 0.4826 |
| Timestral 32k at 80k, 8,192 | 0.7744 / 0.5723 | 0.7728 / 0.4946 | 0.8027 / 0.4971 |
| 8k EMA-ramp run at 80k, 8,192 | 0.8046 / 0.6052 | 0.8864 / 0.5686 | 0.9027 / 0.5519 |
| 8k EMA-ramp run at 80k, 1,024 | 0.8089 / 0.6048 | 0.9179 / 0.5868 | 0.9333 / 0.5587 |

The full-context GM-MASE at 80k minus the best earlier stop (40k, 0.8831): -0.0068, not above 0.0186.
