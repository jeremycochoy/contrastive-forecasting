**60k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 0). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 60k | Width-192 run, EMA fixed, at 60k | Timestral 8k at 60k |
|---|---|---|---|
| 8,192 | 0.8256 / 0.5659 | 0.8330 / 0.5673 | 0.8057 / 0.5437 |
| 1,024 | 0.8566 / 0.5895 | 0.8651 / 0.5901 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 60k | GM-MASE | 0.8256 | 0.8330 | -0.0074 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 60k | GM-CRPS | 0.5659 | 0.5673 | -0.0014 | within noise |
| 8,192 | Timestral 8k at 60k | GM-MASE | 0.8256 | 0.8057 | +0.0199 | worse |
| 8,192 | Timestral 8k at 60k | GM-CRPS | 0.5659 | 0.5437 | +0.0222 | worse |
| 1,024 | Width-192 run, EMA fixed, at 60k | GM-MASE | 0.8566 | 0.8651 | -0.0085 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 60k | GM-CRPS | 0.5895 | 0.5901 | -0.0006 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 60k, 8,192 | 0.7974 / 0.5945 | 0.8590 / 0.5419 | 0.8690 / 0.5194 |
| EMA ramp at 60k, 1,024 | 0.8058 / 0.6002 | 0.9235 / 0.5927 | 0.9326 / 0.5595 |
| Width-192 run, EMA fixed, at 60k, 8,192 | 0.8004 / 0.5883 | 0.8716 / 0.5477 | 0.8839 / 0.5342 |
| Width-192 run, EMA fixed, at 60k, 1,024 | 0.8133 / 0.5969 | 0.9250 / 0.5900 | 0.9511 / 0.5727 |
| Timestral 8k at 60k, 8,192 | 0.7830 / 0.5760 | 0.8266 / 0.5062 | 0.8462 / 0.5022 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| covid_deaths/D/short | 0.07542 | 0.05164 | 1.46 | 41.58 | 40.47 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8249 / 0.5656, EMA fixed 0.8327 / 0.5693, difference -0.0077 / -0.0036.

car_parts/M/short at the context 8,192: CRPS 1.028 (EMA ramp), 1.006 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8263 / 0.5656, EMA fixed 0.8339 / 0.5671, difference -0.0075 / -0.0015.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 60k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8137 / 0.5563 (B4: 0.8256 / 0.5659, difference -0.0119 / -0.0096); at 1,024: 0.8447 / 0.5808 (B4: 0.8566 / 0.5895, difference -0.0119 / -0.0087).
