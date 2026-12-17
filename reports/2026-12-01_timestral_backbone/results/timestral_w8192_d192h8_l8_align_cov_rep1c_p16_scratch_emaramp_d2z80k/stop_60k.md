**60k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 16, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 16 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 60k | Timestral 8k at 60k | 8k EMA-ramp run at 60k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k |
|---|---|---|---|---|
| 8,192 | 0.7989 / 0.5457 | 0.8057 / 0.5437 | 0.8312 / 0.5975 | 0.7788 / 0.5337 |
| 1,024 | 0.8364 / 0.5745 | n/a | 0.8641 / 0.6196 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 60k | GM-MASE | 0.7989 | 0.8057 | -0.0068 | within noise |
| 8,192 | Timestral 8k at 60k | GM-CRPS | 0.5457 | 0.5437 | +0.0020 | within noise |
| 8,192 | 8k EMA-ramp run at 60k | GM-MASE | 0.7989 | 0.8312 | -0.0323 | better |
| 8,192 | 8k EMA-ramp run at 60k | GM-CRPS | 0.5457 | 0.5975 | -0.0518 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k | GM-MASE | 0.7989 | 0.7788 | +0.0201 | worse |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k | GM-CRPS | 0.5457 | 0.5337 | +0.0120 | worse |
| 1,024 | 8k EMA-ramp run at 60k | GM-MASE | 0.8364 | 0.8641 | -0.0277 | better |
| 1,024 | 8k EMA-ramp run at 60k | GM-CRPS | 0.5745 | 0.6196 | -0.0451 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 8,192 | 0.7699 / 0.5725 | 0.8338 / 0.5206 | 0.8431 / 0.5044 |
| This run at 60k, 1,024 | 0.7840 / 0.5847 | 0.9025 / 0.5730 | 0.9182 / 0.5502 |
| Timestral 8k at 60k, 8,192 | 0.7830 / 0.5760 | 0.8266 / 0.5062 | 0.8462 / 0.5022 |
| 8k EMA-ramp run at 60k, 8,192 | 0.8044 / 0.6449 | 0.8607 / 0.5494 | 0.8745 / 0.5319 |
| 8k EMA-ramp run at 60k, 1,024 | 0.8162 / 0.6522 | 0.9232 / 0.5928 | 0.9390 / 0.5664 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k, 8,192 | 0.7700 / 0.5665 | 0.7814 / 0.4985 | 0.7997 / 0.4889 |

The full-context GM-MASE at 60k minus the best earlier stop (20k, 0.8044): -0.0055, not above 0.0186.
