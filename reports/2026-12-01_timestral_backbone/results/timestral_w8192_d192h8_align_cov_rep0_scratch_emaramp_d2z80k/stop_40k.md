**40k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 0). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 40k | Width-192 run, EMA fixed, at 40k | Timestral 8k at 40k |
|---|---|---|---|
| 8,192 | 0.8269 / 0.5697 | 0.8377 / 0.6013 | 0.8106 / 0.5492 |
| 1,024 | 0.8632 / 0.5940 | 0.8630 / 0.6189 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 40k | GM-MASE | 0.8269 | 0.8377 | -0.0108 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 40k | GM-CRPS | 0.5697 | 0.6013 | -0.0316 | better |
| 8,192 | Timestral 8k at 40k | GM-MASE | 0.8269 | 0.8106 | +0.0163 | within noise |
| 8,192 | Timestral 8k at 40k | GM-CRPS | 0.5697 | 0.5492 | +0.0205 | worse |
| 1,024 | Width-192 run, EMA fixed, at 40k | GM-MASE | 0.8632 | 0.8630 | +0.0002 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 40k | GM-CRPS | 0.5940 | 0.6189 | -0.0249 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 40k, 8,192 | 0.8108 / 0.6040 | 0.8419 / 0.5343 | 0.8552 / 0.5213 |
| EMA ramp at 40k, 1,024 | 0.8160 / 0.6089 | 0.9217 / 0.5871 | 0.9368 / 0.5631 |
| Width-192 run, EMA fixed, at 40k, 8,192 | 0.8121 / 0.6585 | 0.8656 / 0.5405 | 0.8793 / 0.5271 |
| Width-192 run, EMA fixed, at 40k, 1,024 | 0.8153 / 0.6550 | 0.9188 / 0.5884 | 0.9407 / 0.5612 |
| Timestral 8k at 40k, 8,192 | 0.7888 / 0.5781 | 0.8289 / 0.5171 | 0.8515 / 0.5098 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| covid_deaths/D/short | 0.07936 | 0.05482 | 1.45 | 43.32 | 39.32 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8260 / 0.5692, EMA fixed 0.8377 / 0.6033, difference -0.0117 / -0.0342.

car_parts/M/short at the context 8,192: CRPS 1.039 (EMA ramp), 167 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8277 / 0.5694, EMA fixed 0.8386 / 0.5703, difference -0.0109 / -0.0009.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 40k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8157 / 0.5589 (B4: 0.8269 / 0.5697, difference -0.0112 / -0.0108); at 1,024: 0.8459 / 0.5835 (B4: 0.8632 / 0.5940, difference -0.0173 / -0.0105).
