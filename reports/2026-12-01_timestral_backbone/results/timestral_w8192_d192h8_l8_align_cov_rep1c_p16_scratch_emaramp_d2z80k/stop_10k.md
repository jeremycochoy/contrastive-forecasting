**10k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 16, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 16 --encoder-layers 8 --forecaster-layers 8 --late-queries off`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 10k | Timestral 8k at 10k | 8k EMA-ramp run at 10k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k |
|---|---|---|---|---|
| 8,192 | 0.8300 / 0.5810 | 0.8362 / 0.5650 | 0.8624 / 0.6121 | 0.8209 / 0.5598 |
| 1,024 | 0.8694 / 0.6097 | n/a | 0.8938 / 0.6430 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 10k | GM-MASE | 0.8300 | 0.8362 | -0.0062 | within noise |
| 8,192 | Timestral 8k at 10k | GM-CRPS | 0.5810 | 0.5650 | +0.0160 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-MASE | 0.8300 | 0.8624 | -0.0324 | better |
| 8,192 | 8k EMA-ramp run at 10k | GM-CRPS | 0.5810 | 0.6121 | -0.0311 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k | GM-MASE | 0.8300 | 0.8209 | +0.0091 | within noise |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k | GM-CRPS | 0.5810 | 0.5598 | +0.0212 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-MASE | 0.8694 | 0.8938 | -0.0244 | better |
| 1,024 | 8k EMA-ramp run at 10k | GM-CRPS | 0.6097 | 0.6430 | -0.0333 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 8,192 | 0.8252 / 0.6339 | 0.8222 / 0.5229 | 0.8506 / 0.5140 |
| This run at 10k, 1,024 | 0.8345 / 0.6416 | 0.9098 / 0.5807 | 0.9251 / 0.5600 |
| Timestral 8k at 10k, 8,192 | 0.8297 / 0.6071 | 0.8367 / 0.5178 | 0.8526 / 0.5108 |
| 8k EMA-ramp run at 10k, 8,192 | 0.8491 / 0.6776 | 0.8759 / 0.5439 | 0.8843 / 0.5278 |
| 8k EMA-ramp run at 10k, 1,024 | 0.8608 / 0.6938 | 0.9287 / 0.5925 | 0.9492 / 0.5718 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k, 8,192 | 0.8221 / 0.6037 | 0.8074 / 0.5096 | 0.8315 / 0.5047 |
