**10k stop** of `timestral_w4096_tau03_cw1` (1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8572 | 0.8614 | -0.0042 (within noise) | 0.5890 | 0.5918 | -0.0028 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8698 | 0.8773 | -0.0075 (within noise) | 0.5975 | 0.6048 | -0.0073 (within noise) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923).

Same path check, not a second sample: `timestral_w4096_tau03_cw1` has the same seed and data as `timestral_w4096_tau03_sigrege01`, and the same loss up to a scale. Difference at this stop (this run minus `timestral_w4096_tau03_sigrege01`):
- full (4,096): GM-MASE -0.0178, GM-CRPS -0.0072
- 1,024: GM-MASE -0.0139, GM-CRPS -0.0063

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8572 / 0.5890 | 0.8229 / 0.5718 | 0.8418 / 0.6157 | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |
| 4 / 0.1 / 1, tau 0.3 (stopped at 28,600 steps) | 0.8750 / 0.5962 | 0.8294 / 0.5753 | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps): best stop so far 25k (0.8229); 50k: +0.0189 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
