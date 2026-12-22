**40k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 32 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 40k | Timestral 8k at 40k | 8k EMA-ramp run at 40k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k |
|---|---|---|---|---|
| 8,192 | 0.8443 / 0.5752 | 0.8106 / 0.5492 | 0.8301 / 0.5705 | 0.7991 / 0.5461 |
| 1,024 | 0.8757 / 0.5971 | n/a | 0.8640 / 0.5977 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 40k | GM-MASE | 0.8443 | 0.8106 | +0.0337 | worse |
| 8,192 | Timestral 8k at 40k | GM-CRPS | 0.5752 | 0.5492 | +0.0260 | worse |
| 8,192 | 8k EMA-ramp run at 40k | GM-MASE | 0.8443 | 0.8301 | +0.0142 | within noise |
| 8,192 | 8k EMA-ramp run at 40k | GM-CRPS | 0.5752 | 0.5705 | +0.0047 | within noise |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k | GM-MASE | 0.8443 | 0.7991 | +0.0452 | worse |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k | GM-CRPS | 0.5752 | 0.5461 | +0.0291 | worse |
| 1,024 | 8k EMA-ramp run at 40k | GM-MASE | 0.8757 | 0.8640 | +0.0117 | within noise |
| 1,024 | 8k EMA-ramp run at 40k | GM-CRPS | 0.5971 | 0.5977 | -0.0006 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 8,192 | 0.8368 / 0.6129 | 0.8405 / 0.5324 | 0.8680 / 0.5263 |
| This run at 40k, 1,024 | 0.8496 / 0.6207 | 0.8925 / 0.5738 | 0.9300 / 0.5616 |
| Timestral 8k at 40k, 8,192 | 0.7888 / 0.5781 | 0.8289 / 0.5171 | 0.8515 / 0.5098 |
| 8k EMA-ramp run at 40k, 8,192 | 0.8055 / 0.6055 | 0.8535 / 0.5333 | 0.8738 / 0.5221 |
| 8k EMA-ramp run at 40k, 1,024 | 0.8146 / 0.6122 | 0.9207 / 0.5898 | 0.9456 / 0.5687 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k, 8,192 | 0.7901 / 0.5754 | 0.7995 / 0.5145 | 0.8227 / 0.5055 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8334): +0.0109, not above 0.0186.
