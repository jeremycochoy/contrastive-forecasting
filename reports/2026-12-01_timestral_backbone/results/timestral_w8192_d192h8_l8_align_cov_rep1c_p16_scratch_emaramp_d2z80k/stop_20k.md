**20k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 16, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 16 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 20k | Timestral 8k at 20k | 8k EMA-ramp run at 20k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 20k |
|---|---|---|---|---|
| 8,192 | 0.8044 / 0.5476 | 0.8015 / 0.5508 | 0.8190 / 0.5654 | 0.7945 / 0.5493 |
| 1,024 | 0.8464 / 0.5838 | n/a | 0.8698 / 0.5997 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 20k | GM-MASE | 0.8044 | 0.8015 | +0.0029 | within noise |
| 8,192 | Timestral 8k at 20k | GM-CRPS | 0.5476 | 0.5508 | -0.0032 | within noise |
| 8,192 | 8k EMA-ramp run at 20k | GM-MASE | 0.8044 | 0.8190 | -0.0146 | within noise |
| 8,192 | 8k EMA-ramp run at 20k | GM-CRPS | 0.5476 | 0.5654 | -0.0178 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 20k | GM-MASE | 0.8044 | 0.7945 | +0.0099 | within noise |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 20k | GM-CRPS | 0.5476 | 0.5493 | -0.0017 | within noise |
| 1,024 | 8k EMA-ramp run at 20k | GM-MASE | 0.8464 | 0.8698 | -0.0234 | better |
| 1,024 | 8k EMA-ramp run at 20k | GM-CRPS | 0.5838 | 0.5997 | -0.0159 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 8,192 | 0.7855 / 0.5834 | 0.8223 / 0.5110 | 0.8375 / 0.4970 |
| This run at 20k, 1,024 | 0.7971 / 0.5938 | 0.9023 / 0.5769 | 0.9290 / 0.5652 |
| Timestral 8k at 20k, 8,192 | 0.7919 / 0.5847 | 0.8014 / 0.5125 | 0.8271 / 0.5063 |
| 8k EMA-ramp run at 20k, 8,192 | 0.8047 / 0.5988 | 0.8296 / 0.5320 | 0.8466 / 0.5169 |
| 8k EMA-ramp run at 20k, 1,024 | 0.8255 / 0.6166 | 0.9194 / 0.5874 | 0.9437 / 0.5691 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 20k, 8,192 | 0.7967 / 0.5898 | 0.7790 / 0.5029 | 0.8044 / 0.4979 |

The full-context GM-MASE at 20k minus the best earlier stop (10k, 0.8300): -0.0256, not above 0.0186.
