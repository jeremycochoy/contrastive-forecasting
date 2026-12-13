**120k stop** of `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8882 | 0.5981 | 0.8572 / 0.6216 | 0.9251 / 0.5748 | 0.9363 / 0.5624 |
| 1,024 | 0.9295 | 0.6444 | 0.8584 / 0.6295 | 1.0210 / 0.7047 | 1.0420 / 0.6263 |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 120k | 0.9028 | -0.0146 (within noise) | 0.6302 | -0.0321 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8668 / 0.6011, 25k 0.8608 / 0.5852, 50k 0.8658 / 0.5900, 75k 0.8733 / 0.5889, 120k 0.8882 / 0.5981.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): 50k: +0.0050 against 25k, no divergence; 75k: +0.0125 against 25k, no divergence; 120k: +0.0274 against 25k, diverges.
