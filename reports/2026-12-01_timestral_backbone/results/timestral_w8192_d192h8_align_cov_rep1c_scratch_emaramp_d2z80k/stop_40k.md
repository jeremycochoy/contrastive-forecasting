**40k stop** of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 1 with a constant positive). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 40k | Width-192 run, EMA fixed, at 40k | Timestral 8k at 40k |
|---|---|---|---|
| 8,192 | 0.8301 / 0.5705 | 0.8377 / 0.6013 | 0.8106 / 0.5492 |
| 1,024 | 0.8640 / 0.5977 | 0.8630 / 0.6189 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 40k | GM-MASE | 0.8301 | 0.8377 | -0.0076 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 40k | GM-CRPS | 0.5705 | 0.6013 | -0.0308 | better |
| 8,192 | Timestral 8k at 40k | GM-MASE | 0.8301 | 0.8106 | +0.0195 | worse |
| 8,192 | Timestral 8k at 40k | GM-CRPS | 0.5705 | 0.5492 | +0.0213 | worse |
| 1,024 | Width-192 run, EMA fixed, at 40k | GM-MASE | 0.8640 | 0.8630 | +0.0010 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 40k | GM-CRPS | 0.5977 | 0.6189 | -0.0212 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 40k, 8,192 | 0.8055 / 0.6055 | 0.8535 / 0.5333 | 0.8738 / 0.5221 |
| EMA ramp at 40k, 1,024 | 0.8146 / 0.6122 | 0.9207 / 0.5898 | 0.9456 / 0.5687 |
| Width-192 run, EMA fixed, at 40k, 8,192 | 0.8121 / 0.6585 | 0.8656 / 0.5405 | 0.8793 / 0.5271 |
| Width-192 run, EMA fixed, at 40k, 1,024 | 0.8153 / 0.6550 | 0.9188 / 0.5884 | 0.9407 / 0.5612 |
| Timestral 8k at 40k, 8,192 | 0.7888 / 0.5781 | 0.8289 / 0.5171 | 0.8515 / 0.5098 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| m4_hourly/H/short | 0.03103 | 0.02672 | 1.16 | 1.27 | 1.717 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8280 / 0.5683, EMA fixed 0.8330 / 0.6002, difference -0.0050 / -0.0320.

car_parts/M/short at the context 8,192: CRPS 1.467 (EMA ramp), 167 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8310 / 0.5681, EMA fixed 0.8386 / 0.5703, difference -0.0076 / -0.0022.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 40k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8175 / 0.5580 (B4: 0.8301 / 0.5705, difference -0.0126 / -0.0125); at 1,024: 0.8466 / 0.5826 (B4: 0.8640 / 0.5977, difference -0.0174 / -0.0151).
