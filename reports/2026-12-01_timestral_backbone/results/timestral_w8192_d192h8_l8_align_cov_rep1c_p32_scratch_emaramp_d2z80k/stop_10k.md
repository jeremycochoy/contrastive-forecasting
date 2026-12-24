**10k stop** of `timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k` (window 8,192, batch 256, 8 encoder and 8 forecaster layers, patch 32, from scratch, the EMA ramp, L_rep weight 1 with a constant positive; the flags of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` with `--patch 32 --encoder-layers 8 --forecaster-layers 8`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode (score.py of 8090b8a0, `--decode timestral`); the 8k EMA-ramp run, the B4 decode (score.py of 3c5e53e4); the Timestral runs, their own scores (score_runs_box of Timestral #25).

| Context | This run at 10k | Timestral 8k at 10k | 8k EMA-ramp run at 10k | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k |
|---|---|---|---|---|
| 8,192 | 0.8710 / 0.5877 | 0.8362 / 0.5650 | 0.8624 / 0.6121 | 0.8209 / 0.5598 |
| 1,024 | 0.8916 / 0.6083 | n/a | 0.8938 / 0.6430 | n/a |

This run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Timestral 8k at 10k | GM-MASE | 0.8710 | 0.8362 | +0.0348 | worse |
| 8,192 | Timestral 8k at 10k | GM-CRPS | 0.5877 | 0.5650 | +0.0227 | worse |
| 8,192 | 8k EMA-ramp run at 10k | GM-MASE | 0.8710 | 0.8624 | +0.0086 | within noise |
| 8,192 | 8k EMA-ramp run at 10k | GM-CRPS | 0.5877 | 0.6121 | -0.0244 | better |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k | GM-MASE | 0.8710 | 0.8209 | +0.0501 | worse |
| 8,192 | Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k | GM-CRPS | 0.5877 | 0.5598 | +0.0279 | worse |
| 1,024 | 8k EMA-ramp run at 10k | GM-MASE | 0.8916 | 0.8938 | -0.0022 | within noise |
| 1,024 | 8k EMA-ramp run at 10k | GM-CRPS | 0.6083 | 0.6430 | -0.0347 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 10k, 8,192 | 0.8556 / 0.6288 | 0.8893 / 0.5423 | 0.8938 / 0.5338 |
| This run at 10k, 1,024 | 0.8668 / 0.6363 | 0.9143 / 0.5814 | 0.9359 / 0.5660 |
| Timestral 8k at 10k, 8,192 | 0.8297 / 0.6071 | 0.8367 / 0.5178 | 0.8526 / 0.5108 |
| 8k EMA-ramp run at 10k, 8,192 | 0.8491 / 0.6776 | 0.8759 / 0.5439 | 0.8843 / 0.5278 |
| 8k EMA-ramp run at 10k, 1,024 | 0.8608 / 0.6938 | 0.9287 / 0.5925 | 0.9492 / 0.5718 |
| Timestral BlueMix-8k-Conv3-D2Z80k (moirai_cov8h_d2z_conv3) at 10k, 8,192 | 0.8221 / 0.6037 | 0.8074 / 0.5096 | 0.8315 / 0.5047 |

The decode test (the order of the orchestrator of about 22:15 UTC): the same 10k head with `--decode ours` (score.py of 8090b8a0) at the context 8,192 (folder `ours_c8192_8090b8a0`): 0.8928 / 0.6400, against 0.8710 / 0.5877 with `--decode timestral`. Its GM-MASE is above 0.8810 (the 8k EMA-ramp rep1c run at 10k, 0.8624, plus 0.0186): the orchestrator then started the patch-16 run (timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k).
