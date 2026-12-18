**80k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 16, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 16 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 80k | Timestral 8k at 80k | 8k EMA-ramp run at 80k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 80k |
|---|---|---|---|---|
| 8,192 | 0.8088 / 0.5569 | 0.8068 / 0.5416 | 0.8423 / 0.5853 | 0.7795 / 0.5323 |
| 1,024 | 0.8352 / 0.5733 | n/a | 0.8575 / 0.5907 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 80k | GM-MASE | 0.8088 | 0.8068 | +0.0020 | within noise |
| 8,192 | Timestral 8k at 80k | GM-CRPS | 0.5569 | 0.5416 | +0.0153 | worse |
| 8,192 | 8k EMA-ramp run at 80k | GM-MASE | 0.8088 | 0.8423 | -0.0335 | better |
| 8,192 | 8k EMA-ramp run at 80k | GM-CRPS | 0.5569 | 0.5853 | -0.0284 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 80k | GM-MASE | 0.8088 | 0.7795 | +0.0293 | worse |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 80k | GM-CRPS | 0.5569 | 0.5323 | +0.0246 | worse |
| 1,024 | 8k EMA-ramp run at 80k | GM-MASE | 0.8352 | 0.8575 | -0.0223 | better |
| 1,024 | 8k EMA-ramp run at 80k | GM-CRPS | 0.5733 | 0.5907 | -0.0174 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 8,192 | 0.7700 / 0.5738 | 0.8547 / 0.5426 | 0.8703 / 0.5285 |
| This run at 80k, 1,024 | 0.7817 / 0.5820 | 0.9032 / 0.5734 | 0.9185 / 0.5513 |
| Timestral 8k at 80k, 8,192 | 0.7719 / 0.5678 | 0.8456 / 0.5119 | 0.8640 / 0.5065 |
| 8k EMA-ramp run at 80k, 8,192 | 0.8046 / 0.6052 | 0.8864 / 0.5686 | 0.9027 / 0.5519 |
| 8k EMA-ramp run at 80k, 1,024 | 0.8089 / 0.6048 | 0.9179 / 0.5868 | 0.9333 / 0.5587 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 80k, 8,192 | 0.7586 / 0.5586 | 0.7993 / 0.5059 | 0.8161 / 0.4936 |

The full-context GM-MASE at 80k minus the best earlier stop (60k, 0.7989): +0.0099, not above 0.0186.
