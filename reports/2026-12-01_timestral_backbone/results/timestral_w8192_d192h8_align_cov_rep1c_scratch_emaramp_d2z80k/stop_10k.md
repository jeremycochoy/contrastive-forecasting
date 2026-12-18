**10k stop** of `timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k` (the flags of the width-192 run with `--ema-schedule ramp`: the teacher momentum ramps from 0.99995 to 1 at step 80,000, L_rep weight 1 with a constant positive). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | EMA ramp at 10k | Width-192 run, EMA fixed, at 10k | Timestral 8k at 10k |
|---|---|---|---|
| 8,192 | 0.8624 / 0.6121 | 0.8532 / 0.5771 | 0.8362 / 0.5650 |
| 1,024 | 0.8938 / 0.6430 | 0.8849 / 0.6067 | n/a |

The EMA-ramp run minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Width-192 run, EMA fixed, at 10k | GM-MASE | 0.8624 | 0.8532 | +0.0092 | within noise |
| 8,192 | Width-192 run, EMA fixed, at 10k | GM-CRPS | 0.6121 | 0.5771 | +0.0350 | worse |
| 8,192 | Timestral 8k at 10k | GM-MASE | 0.8624 | 0.8362 | +0.0262 | worse |
| 8,192 | Timestral 8k at 10k | GM-CRPS | 0.6121 | 0.5650 | +0.0471 | worse |
| 1,024 | Width-192 run, EMA fixed, at 10k | GM-MASE | 0.8938 | 0.8849 | +0.0089 | within noise |
| 1,024 | Width-192 run, EMA fixed, at 10k | GM-CRPS | 0.6430 | 0.6067 | +0.0363 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| EMA ramp at 10k, 8,192 | 0.8491 / 0.6776 | 0.8759 / 0.5439 | 0.8843 / 0.5278 |
| EMA ramp at 10k, 1,024 | 0.8608 / 0.6938 | 0.9287 / 0.5925 | 0.9492 / 0.5718 |
| Width-192 run, EMA fixed, at 10k, 8,192 | 0.8500 / 0.6194 | 0.8478 / 0.5329 | 0.8671 / 0.5193 |
| Width-192 run, EMA fixed, at 10k, 1,024 | 0.8496 / 0.6261 | 0.9280 / 0.5991 | 0.9389 / 0.5655 |
| Timestral 8k at 10k, 8,192 | 0.8297 / 0.6071 | 0.8367 / 0.5178 | 0.8526 / 0.5108 |

The configuration with the largest CRPS ratio (EMA ramp over EMA fixed) at the context 8,192:

| Configuration | CRPS, EMA ramp | CRPS, EMA fixed | Ratio | MASE, EMA ramp | MASE, EMA fixed |
|---|---|---|---|---|---|
| car_parts/M/short | 184.6 | 1.1 | 168 | 0.9519 | 0.9438 |

Over the other 96 configurations at the context 8,192 (GM-MASE / GM-CRPS): EMA ramp 0.8631 / 0.5801, EMA fixed 0.8540 / 0.5765, difference +0.0092 / +0.0036.

car_parts/M/short at the context 8,192: CRPS 184.6 (EMA ramp), 1.1 (EMA fixed). Without it, over 96 configurations: EMA ramp 0.8631 / 0.5801, EMA fixed 0.8540 / 0.5765, difference +0.0092 / +0.0036.

The re-score with the Timestral decode (the order of the orchestrator of about 04:28 UTC on 2026-12-17, cf-513am): the same 10k head, score.py of 8090b8a0 with `--decode timestral`, the folders `ts_8090b8a0` and `ts_c1024_8090b8a0`; GM-MASE / GM-CRPS at 8,192: 0.8489 / 0.5807 (B4: 0.8624 / 0.6121, difference -0.0135 / -0.0314); at 1,024: 0.8733 / 0.6015 (B4: 0.8938 / 0.6430, difference -0.0205 / -0.0415).
