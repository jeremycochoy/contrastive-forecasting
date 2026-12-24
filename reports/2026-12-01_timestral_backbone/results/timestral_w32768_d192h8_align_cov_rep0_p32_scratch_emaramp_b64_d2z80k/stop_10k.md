**10k stop** of `timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 0; the flags of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 10k | Timestral 32k at 10k | 8k EMA-ramp run at 10k |
|---|---|---|---|
| 32,768 | 0.9604 / 0.6723 | n/a | n/a |
| 8,192 | 0.9528 / 0.6670 | 0.8626 / 0.5904 | 0.8543 / 0.6136 |
| 1,024 | 0.9972 / 0.7059 | n/a | 0.8871 / 0.6477 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 10k | GM-MASE | 0.9528 | 0.8626 | +0.0902 | worse |
| 8,192 | Timestral 32k at 10k | GM-CRPS | 0.6670 | 0.5904 | +0.0766 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-MASE | 0.9528 | 0.8543 | +0.0985 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-CRPS | 0.6670 | 0.6136 | +0.0534 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-MASE | 0.9972 | 0.8871 | +0.1101 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-CRPS | 0.7059 | 0.6477 | +0.0582 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.9797 / 0.7596 | 0.9443 / 0.5888 | 0.9273 / 0.5574 |
| This run at 10k, 8,192 | 0.9726 / 0.7545 | 0.9303 / 0.5797 | 0.9246 / 0.5558 |
| This run at 10k, 1,024 | 0.9842 / 0.7672 | 1.0077 / 0.6500 | 1.0212 / 0.6164 |
| Timestral 32k at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| 8k EMA-ramp run at 10k, 8,192 | 0.8468 / 0.6929 | 0.8543 / 0.5277 | 0.8743 / 0.5190 |
| 8k EMA-ramp run at 10k, 1,024 | 0.8493 / 0.7039 | 0.9312 / 0.5966 | 0.9475 / 0.5654 |

The decode test (the order of the orchestrator of about 22:00 UTC): the same 10k head with `--decode ours` (score.py of 8090b8a0) at the context 8,192 (folder `ours_c8192_8090b8a0`): 0.9851 / 0.7363, against 0.9528 / 0.6670 with `--decode timestral`. The difference (ours minus timestral): +0.0323 / +0.0693.
