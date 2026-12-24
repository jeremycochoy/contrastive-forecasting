**10k stop** of `timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k` (window 32,768, batch 64, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--window 32768 --batch-size 64 --patch 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 10k | Timestral 32k at 10k | 8k EMA-ramp run at 10k |
|---|---|---|---|
| 32,768 | 0.9571 / 0.6459 | n/a | n/a |
| 8,192 | 0.9541 / 0.6425 | 0.8626 / 0.5904 | 0.8624 / 0.6121 |
| 1,024 | 0.9860 / 0.6789 | n/a | 0.8938 / 0.6430 |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 32k at 10k | GM-MASE | 0.9541 | 0.8626 | +0.0915 | worse |
| 8,192 | Timestral 32k at 10k | GM-CRPS | 0.6425 | 0.5904 | +0.0521 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-MASE | 0.9541 | 0.8624 | +0.0917 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-CRPS | 0.6425 | 0.6121 | +0.0304 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-MASE | 0.9860 | 0.8938 | +0.0922 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-CRPS | 0.6789 | 0.6430 | +0.0359 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 32,768 | 0.9596 / 0.6991 | 0.9538 / 0.5976 | 0.9536 / 0.5676 |
| This run at 10k, 8,192 | 0.9546 / 0.6943 | 0.9484 / 0.5938 | 0.9587 / 0.5673 |
| This run at 10k, 1,024 | 0.9649 / 0.7044 | 1.0066 / 0.6623 | 1.0223 / 0.6319 |
| Timestral 32k at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |
| 8k EMA-ramp run at 10k, 8,192 | 0.8491 / 0.6776 | 0.8759 / 0.5439 | 0.8843 / 0.5278 |
| 8k EMA-ramp run at 10k, 1,024 | 0.8608 / 0.6938 | 0.9287 / 0.5925 | 0.9492 / 0.5718 |
