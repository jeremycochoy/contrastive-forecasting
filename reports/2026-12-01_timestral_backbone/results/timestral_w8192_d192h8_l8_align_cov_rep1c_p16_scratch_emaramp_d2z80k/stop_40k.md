**40k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 16, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 16 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 40k | Timestral 8k at 40k | 8k EMA-ramp run at 40k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k |
|---|---|---|---|---|
| 8,192 | 0.8096 / 0.5528 | 0.8106 / 0.5492 | 0.8301 / 0.5705 | 0.7991 / 0.5461 |
| 1,024 | 0.8427 / 0.5796 | n/a | 0.8640 / 0.5977 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 40k | GM-MASE | 0.8096 | 0.8106 | -0.0010 | within noise |
| 8,192 | Timestral 8k at 40k | GM-CRPS | 0.5528 | 0.5492 | +0.0036 | within noise |
| 8,192 | 8k EMA-ramp run at 40k | GM-MASE | 0.8096 | 0.8301 | -0.0205 | better |
| 8,192 | 8k EMA-ramp run at 40k | GM-CRPS | 0.5528 | 0.5705 | -0.0177 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k | GM-MASE | 0.8096 | 0.7991 | +0.0105 | within noise |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k | GM-CRPS | 0.5528 | 0.5461 | +0.0067 | within noise |
| 1,024 | 8k EMA-ramp run at 40k | GM-MASE | 0.8427 | 0.8640 | -0.0213 | better |
| 1,024 | 8k EMA-ramp run at 40k | GM-CRPS | 0.5796 | 0.5977 | -0.0181 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 8,192 | 0.7799 / 0.5813 | 0.8424 / 0.5242 | 0.8581 / 0.5108 |
| This run at 40k, 1,024 | 0.7911 / 0.5914 | 0.9023 / 0.5741 | 0.9288 / 0.5551 |
| Timestral 8k at 40k, 8,192 | 0.7888 / 0.5781 | 0.8289 / 0.5171 | 0.8515 / 0.5098 |
| 8k EMA-ramp run at 40k, 8,192 | 0.8055 / 0.6055 | 0.8535 / 0.5333 | 0.8738 / 0.5221 |
| 8k EMA-ramp run at 40k, 1,024 | 0.8146 / 0.6122 | 0.9207 / 0.5898 | 0.9456 / 0.5687 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 40k, 8,192 | 0.7901 / 0.5754 | 0.7995 / 0.5145 | 0.8227 / 0.5055 |

The full-context GM-MASE at 40k minus the best earlier stop (20k, 0.8044): +0.0052, not above 0.0186.
