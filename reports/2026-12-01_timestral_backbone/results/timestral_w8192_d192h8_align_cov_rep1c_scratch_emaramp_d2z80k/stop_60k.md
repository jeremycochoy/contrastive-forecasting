**60k stop** of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 1 with a constant positive). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 60k | Width-192 run, EMA fixed, at 60k | Timestral 8k at 60k |
|---|---|---|---|
| 8,192 | 0.8312 / 0.5975 | 0.8330 / 0.5673 | 0.8057 / 0.5437 |
| 1,024 | 0.8641 / 0.6196 | 0.8651 / 0.5901 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 60k | GM-MASE | 0.8312 | 0.8330 | -0.0018 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 60k | GM-CRPS | 0.5975 | 0.5673 | +0.0302 | worse |
| 8,192 | Timestral 8k at 60k | GM-MASE | 0.8312 | 0.8057 | +0.0255 | worse |
| 8,192 | Timestral 8k at 60k | GM-CRPS | 0.5975 | 0.5437 | +0.0538 | worse |
| 1,024 | Width-192 run, EMA fixed, at 60k | GM-MASE | 0.8641 | 0.8651 | -0.0010 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 60k | GM-CRPS | 0.6196 | 0.5901 | +0.0295 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 60k, 8,192 | 0.8044 / 0.6449 | 0.8607 / 0.5494 | 0.8745 / 0.5319 |
| EMA ramp at 60k, 1,024 | 0.8162 / 0.6522 | 0.9232 / 0.5928 | 0.9390 / 0.5664 |
| Width-192 run, EMA fixed, at 60k, 8,192 | 0.8004 / 0.5883 | 0.8716 / 0.5477 | 0.8839 / 0.5342 |
| Width-192 run, EMA fixed, at 60k, 1,024 | 0.8133 / 0.5969 | 0.9250 / 0.5900 | 0.9511 / 0.5727 |
| Timestral 8k at 60k, 8,192 | 0.7830 / 0.5760 | 0.8266 / 0.5062 | 0.8462 / 0.5022 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| electricity/D/short | 4.579 | 0.05847 | 78.3 | 1.508 | 1.48 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8320 / 0.5713, EMA fixed 0.8340 / 0.5674, difference -0.0020 / +0.0039.

car_parts/M/short at the context 8,192: CRPS 1.03 (EMA ramp), 1.006 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8320 / 0.5974, EMA fixed 0.8339 / 0.5671, difference -0.0019 / +0.0303.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 60k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8195 / 0.5622 (B4: 0.8312 / 0.5975, difference -0.0117 / -0.0353); at 1,024: 0.8488 / 0.5862 (B4: 0.8641 / 0.6196, difference -0.0153 / -0.0334).
