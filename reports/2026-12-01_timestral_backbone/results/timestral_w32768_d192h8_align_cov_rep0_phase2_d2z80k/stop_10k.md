**10k stop** of `timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k` (phase 2: window 32,768, batch 64, from the `_r4_80k` save of stage one, D2Z over 80,000 steps). B4, 97 configs, GM-MASE / GM-CRPS. Lower is better.

| Context | Phase 2 at 10k | Start (stage one at 80k) | Timestral 32k at 10k |
|---|---|---|---|
| 32,768 | 0.9008 / 0.6149 | n/a | n/a |
| 8,192 | 0.8916 / 0.6095 | 0.8370 / 0.5653 | 0.8626 / 0.5904 |
| 1,024 | 0.9502 / 0.6503 | 0.8671 / 0.5884 | n/a |

Phase 2 minus the reference at the same context. Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 8,192 | Start (stage one at 80k) | GM-MASE | 0.8916 | 0.8370 | +0.0546 | worse |
| 8,192 | Start (stage one at 80k) | GM-CRPS | 0.6095 | 0.5653 | +0.0442 | worse |
| 8,192 | Timestral 32k at 10k | GM-MASE | 0.8916 | 0.8626 | +0.0290 | worse |
| 8,192 | Timestral 32k at 10k | GM-CRPS | 0.6095 | 0.5904 | +0.0191 | worse |
| 1,024 | Start (stage one at 80k) | GM-MASE | 0.9502 | 0.8671 | +0.0831 | worse |
| 1,024 | Start (stage one at 80k) | GM-CRPS | 0.6503 | 0.5884 | +0.0619 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| Phase 2 at 10k, 32,768 | 0.9096 / 0.6703 | 0.8856 / 0.5582 | 0.8935 / 0.5403 |
| Phase 2 at 10k, 8,192 | 0.9036 / 0.6661 | 0.8700 / 0.5505 | 0.8823 / 0.5346 |
| Phase 2 at 10k, 1,024 | 0.9068 / 0.6722 | 0.9889 / 0.6298 | 1.0316 / 0.6157 |
| Start (stage one at 80k), 8,192 | 0.8080 / 0.5910 | 0.8730 / 0.5415 | 0.8803 / 0.5254 |
| Start (stage one at 80k), 1,024 | 0.8209 / 0.5986 | 0.9198 / 0.5847 | 0.9433 / 0.5661 |
| Timestral 32k at 10k, 8,192 | 0.8962 / 0.6543 | 0.8075 / 0.5202 | 0.8338 / 0.5121 |

The head of this stop: train_head.py of code 3c5e53e4 on GPU 1 of cf-513aj, 256 windows of 32,768 values, D2Z over 15,000
steps. Its first run trained from step 1 at 10:33 UTC to about step 13,700 (its losses CSV keeps steps 1 to 12,237), and
the runner stopped it at 11:32 UTC (the order of the user to stop the EMA-fixed work). It resumed from its 10k head save with
`--resume` at 16:52 UTC (the order of the user of about 11:40 UTC). The resumed run (`_resblock_r2`) trained steps 10,001 to
15,000. A resumed head reads new windows. Phase 2 has the EMA momentum fixed at 0.99995.
