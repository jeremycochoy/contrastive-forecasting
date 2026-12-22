**20k stop** of `timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 0). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 20k | Width-192 run, EMA fixed, at 20k | Timestral 8k at 20k |
|---|---|---|---|
| 8,192 | 0.8302 / 0.5783 | 0.8264 / 0.5643 | 0.8015 / 0.5508 |
| 1,024 | 0.8609 / 0.6089 | 0.8623 / 0.5942 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 20k | GM-MASE | 0.8302 | 0.8264 | +0.0038 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 20k | GM-CRPS | 0.5783 | 0.5643 | +0.0140 | worse |
| 8,192 | Timestral 8k at 20k | GM-MASE | 0.8302 | 0.8015 | +0.0287 | worse |
| 8,192 | Timestral 8k at 20k | GM-CRPS | 0.5783 | 0.5508 | +0.0275 | worse |
| 1,024 | Width-192 run, EMA fixed, at 20k | GM-MASE | 0.8609 | 0.8623 | -0.0014 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 20k | GM-CRPS | 0.6089 | 0.5942 | +0.0147 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 20k, 8,192 | 0.8115 / 0.6284 | 0.8477 / 0.5231 | 0.8630 / 0.5143 |
| EMA ramp at 20k, 1,024 | 0.8249 / 0.6436 | 0.9003 / 0.5764 | 0.9206 / 0.5562 |
| Width-192 run, EMA fixed, at 20k, 8,192 | 0.8136 / 0.6052 | 0.8343 / 0.5205 | 0.8526 / 0.5093 |
| Width-192 run, EMA fixed, at 20k, 1,024 | 0.8191 / 0.6127 | 0.9138 / 0.5820 | 0.9309 / 0.5598 |
| Timestral 8k at 20k, 8,192 | 0.7919 / 0.5847 | 0.8014 / 0.5125 | 0.8271 / 0.5063 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| m4_yearly/A/short | 3.057 | 0.1748 | 17.5 | 5.491 | 5.201 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8258 / 0.5567, EMA fixed 0.8224 / 0.5595, difference +0.0034 / -0.0028.

car_parts/M/short at the context 8,192: CRPS 1.042 (EMA ramp), 3.548 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8309 / 0.5780, EMA fixed 0.8271 / 0.5567, difference +0.0038 / +0.0213.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 20k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8168 / 0.5598 (B4: 0.8302 / 0.5783, difference -0.0134 / -0.0185); at 1,024: 0.8479 / 0.5875 (B4: 0.8609 / 0.6089, difference -0.0130 / -0.0214).
