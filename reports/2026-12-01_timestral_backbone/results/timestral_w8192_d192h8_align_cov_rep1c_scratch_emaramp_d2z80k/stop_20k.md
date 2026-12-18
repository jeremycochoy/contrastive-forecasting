**20k stop** of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 1 with a constant positive). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 20k | Width-192 run, EMA fixed, at 20k | Timestral 8k at 20k |
|---|---|---|---|
| 8,192 | 0.8190 / 0.5654 | 0.8264 / 0.5643 | 0.8015 / 0.5508 |
| 1,024 | 0.8698 / 0.5997 | 0.8623 / 0.5942 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 20k | GM-MASE | 0.8190 | 0.8264 | -0.0074 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 20k | GM-CRPS | 0.5654 | 0.5643 | +0.0011 | within noise |
| 8,192 | Timestral 8k at 20k | GM-MASE | 0.8190 | 0.8015 | +0.0175 | within noise |
| 8,192 | Timestral 8k at 20k | GM-CRPS | 0.5654 | 0.5508 | +0.0146 | worse |
| 1,024 | Width-192 run, EMA fixed, at 20k | GM-MASE | 0.8698 | 0.8623 | +0.0075 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 20k | GM-CRPS | 0.5997 | 0.5942 | +0.0055 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 20k, 8,192 | 0.8047 / 0.5988 | 0.8296 / 0.5320 | 0.8466 / 0.5169 |
| EMA ramp at 20k, 1,024 | 0.8255 / 0.6166 | 0.9194 / 0.5874 | 0.9437 / 0.5691 |
| Width-192 run, EMA fixed, at 20k, 8,192 | 0.8136 / 0.6052 | 0.8343 / 0.5205 | 0.8526 / 0.5093 |
| Width-192 run, EMA fixed, at 20k, 1,024 | 0.8191 / 0.6127 | 0.9138 / 0.5820 | 0.9309 / 0.5598 |
| Timestral 8k at 20k, 8,192 | 0.7919 / 0.5847 | 0.8014 / 0.5125 | 0.8271 / 0.5063 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| solar/W/short | 0.2234 | 0.162 | 1.38 | 1.423 | 1.125 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8176 / 0.5617, EMA fixed 0.8271 / 0.5624, difference -0.0095 / -0.0008.

car_parts/M/short at the context 8,192: CRPS 1.029 (EMA ramp), 3.548 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8196 / 0.5650, EMA fixed 0.8271 / 0.5567, difference -0.0075 / +0.0083.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 20k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8108 / 0.5557 (B4: 0.8190 / 0.5654, difference -0.0082 / -0.0097); at 1,024: 0.8515 / 0.5853 (B4: 0.8698 / 0.5997, difference -0.0183 / -0.0144).
