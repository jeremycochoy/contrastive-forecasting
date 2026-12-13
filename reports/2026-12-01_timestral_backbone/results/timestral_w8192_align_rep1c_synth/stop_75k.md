**75k stop** of `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8733 | 0.5889 | 0.8453 / 0.6121 | 0.9011 / 0.5646 | 0.9221 / 0.5550 |
| 1,024 | 0.9258 | 0.6346 | 0.8618 / 0.6346 | 1.0120 / 0.6542 | 1.0220 / 0.6158 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 70k | 0.9202 | -0.0469 (better) | 0.6348 | -0.0459 (better) |
| 80k | 0.9043 | -0.0310 (better) | 0.6283 | -0.0394 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8668 / 0.6011, 25k 0.8608 / 0.5852, 50k 0.8658 / 0.5900, 75k 0.8733 / 0.5889.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0050 against 25k, no divergence; 75k: +0.0125 against 25k, no divergence.
