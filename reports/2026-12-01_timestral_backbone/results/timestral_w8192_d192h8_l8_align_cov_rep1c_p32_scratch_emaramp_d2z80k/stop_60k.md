**60k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 32 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 60k | Timestral 8k at 60k | 8k EMA-ramp run at 60k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k |
|---|---|---|---|---|
| 8,192 | 0.8100 / 0.5530 | 0.8057 / 0.5437 | 0.8312 / 0.5975 | 0.7788 / 0.5337 |
| 1,024 | 0.8505 / 0.5830 | n/a | 0.8641 / 0.6196 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 60k | GM-MASE | 0.8100 | 0.8057 | +0.0043 | within noise |
| 8,192 | Timestral 8k at 60k | GM-CRPS | 0.5530 | 0.5437 | +0.0093 | within noise |
| 8,192 | 8k EMA-ramp run at 60k | GM-MASE | 0.8100 | 0.8312 | -0.0212 | better |
| 8,192 | 8k EMA-ramp run at 60k | GM-CRPS | 0.5530 | 0.5975 | -0.0445 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k | GM-MASE | 0.8100 | 0.7788 | +0.0312 | worse |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k | GM-CRPS | 0.5530 | 0.5337 | +0.0193 | worse |
| 1,024 | 8k EMA-ramp run at 60k | GM-MASE | 0.8505 | 0.8641 | -0.0136 | within noise |
| 1,024 | 8k EMA-ramp run at 60k | GM-CRPS | 0.5830 | 0.6196 | -0.0366 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 8,192 | 0.7936 / 0.5864 | 0.8144 / 0.5132 | 0.8498 / 0.5108 |
| This run at 60k, 1,024 | 0.8073 / 0.5981 | 0.8966 / 0.5723 | 0.9247 / 0.5553 |
| Timestral 8k at 60k, 8,192 | 0.7830 / 0.5760 | 0.8266 / 0.5062 | 0.8462 / 0.5022 |
| 8k EMA-ramp run at 60k, 8,192 | 0.8044 / 0.6449 | 0.8607 / 0.5494 | 0.8745 / 0.5319 |
| 8k EMA-ramp run at 60k, 1,024 | 0.8162 / 0.6522 | 0.9232 / 0.5928 | 0.9390 / 0.5664 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 60k, 8,192 | 0.7700 / 0.5665 | 0.7814 / 0.4985 | 0.7997 / 0.4889 |

The full-context GM-MASE at 60k minus the best earlier stop (20k, 0.8334): -0.0234, not above 0.0186.
