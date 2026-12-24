**80k stop** of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 1 with a constant positive). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 80k | Width-192 run, EMA fixed, at 80k | Timestral 8k at 80k |
|---|---|---|---|
| 8,192 | 0.8423 / 0.5853 | 0.8370 / 0.5653 | 0.8068 / 0.5416 |
| 1,024 | 0.8575 / 0.5907 | 0.8671 / 0.5884 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 80k | GM-MASE | 0.8423 | 0.8370 | +0.0053 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 80k | GM-CRPS | 0.5853 | 0.5653 | +0.0200 | worse |
| 8,192 | Timestral 8k at 80k | GM-MASE | 0.8423 | 0.8068 | +0.0355 | worse |
| 8,192 | Timestral 8k at 80k | GM-CRPS | 0.5853 | 0.5416 | +0.0437 | worse |
| 1,024 | Width-192 run, EMA fixed, at 80k | GM-MASE | 0.8575 | 0.8671 | -0.0096 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 80k | GM-CRPS | 0.5907 | 0.5884 | +0.0023 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 80k, 8,192 | 0.8046 / 0.6052 | 0.8864 / 0.5686 | 0.9027 / 0.5519 |
| EMA ramp at 80k, 1,024 | 0.8089 / 0.6048 | 0.9179 / 0.5868 | 0.9333 / 0.5587 |
| Width-192 run, EMA fixed, at 80k, 8,192 | 0.8080 / 0.5910 | 0.8730 / 0.5415 | 0.8803 / 0.5254 |
| Width-192 run, EMA fixed, at 80k, 1,024 | 0.8209 / 0.5986 | 0.9198 / 0.5847 | 0.9433 / 0.5661 |
| Timestral 8k at 80k, 8,192 | 0.7719 / 0.5678 | 0.8456 / 0.5119 | 0.8640 / 0.5065 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| solar/10T/long | 0.6658 | 0.3781 | 1.76 | 1.629 | 0.9894 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8354 / 0.5821, EMA fixed 0.8344 / 0.5654, difference +0.0010 / +0.0167.

car_parts/M/short at the context 8,192: CRPS 1.035 (EMA ramp), 0.9978 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8434 / 0.5851, EMA fixed 0.8380 / 0.5652, difference +0.0053 / +0.0199.

The re-score with the Timestral decode (the order of the orchestrator of about 21:23 UTC on 2026-12-16, cf-513am): the same 80k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8205 / 0.5663 (B4: 0.8423 / 0.5853, difference -0.0218 / -0.0190); at 1,024: 0.8422 / 0.5805 (B4: 0.8575 / 0.5907, difference -0.0153 / -0.0102).
