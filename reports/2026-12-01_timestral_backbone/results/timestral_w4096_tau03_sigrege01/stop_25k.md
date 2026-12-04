**25k stop** of `timestral_w4096_tau03_sigrege01` (4 / 0.1 / 1, tau 0.3 (stopped at 28,600 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8294 | 0.8295 | -0.0001 (within noise) | 0.5753 | 0.5785 | -0.0032 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8519 | 0.8568 | -0.0049 (within noise) | 0.5884 | 0.5953 | -0.0069 (within noise) |

Compared files: `results/run6/eval/25k/b4_76227923/summary.txt` (score code 76227923), `results/run6/eval/25k/b4_c1024_76227923/summary.txt` (score code 76227923).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| 4 / 0.1 / 1, tau 0.3 (stopped at 28,600 steps) | 0.8750 / 0.5962 | 0.8294 / 0.5753 | - | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 4 / 0.1 / 1, tau 0.3 (stopped at 28,600 steps): best stop so far 25k (0.8294); no stop at 50k or later yet.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
