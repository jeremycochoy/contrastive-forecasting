**80k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 0). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 80k | Width-192 run, EMA fixed, at 80k | Timestral 8k at 80k |
|---|---|---|---|
| 8,192 | 0.8323 / 0.5687 | 0.8370 / 0.5653 | 0.8068 / 0.5416 |
| 1,024 | 0.8589 / 0.5907 | 0.8671 / 0.5884 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 80k | GM-MASE | 0.8323 | 0.8370 | -0.0047 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 80k | GM-CRPS | 0.5687 | 0.5653 | +0.0034 | within noise |
| 8,192 | Timestral 8k at 80k | GM-MASE | 0.8323 | 0.8068 | +0.0255 | worse |
| 8,192 | Timestral 8k at 80k | GM-CRPS | 0.5687 | 0.5416 | +0.0271 | worse |
| 1,024 | Width-192 run, EMA fixed, at 80k | GM-MASE | 0.8589 | 0.8671 | -0.0082 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 80k | GM-CRPS | 0.5907 | 0.5884 | +0.0023 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 80k, 8,192 | 0.8019 / 0.5980 | 0.8689 / 0.5408 | 0.8786 / 0.5244 |
| EMA ramp at 80k, 1,024 | 0.8060 / 0.6020 | 0.9236 / 0.5899 | 0.9432 / 0.5628 |
| Width-192 run, EMA fixed, at 80k, 8,192 | 0.8080 / 0.5910 | 0.8730 / 0.5415 | 0.8803 / 0.5254 |
| Width-192 run, EMA fixed, at 80k, 1,024 | 0.8209 / 0.5986 | 0.9198 / 0.5847 | 0.9433 / 0.5661 |
| Timestral 8k at 80k, 8,192 | 0.7719 / 0.5678 | 0.8456 / 0.5119 | 0.8640 / 0.5065 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| bizitobs_l2c/H/long | 0.4421 | 0.3242 | 1.36 | 0.9539 | 0.6906 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8342 / 0.5699, EMA fixed 0.8418 / 0.5683, difference -0.0077 / +0.0016.

car_parts/M/short at the context 8,192: CRPS 1.028 (EMA ramp), 0.9978 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8332 / 0.5684, EMA fixed 0.8380 / 0.5652, difference -0.0048 / +0.0033.

The re-score with the Timestral decode (the order of the orchestrator of about 21:23 UTC on 2026-12-16, cf-513am): the same 80k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8132 / 0.5550 (B4: 0.8323 / 0.5687, difference -0.0191 / -0.0137); at 1,024: 0.8419 / 0.5782 (B4: 0.8589 / 0.5907, difference -0.0170 / -0.0125).
