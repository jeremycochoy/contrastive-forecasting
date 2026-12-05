**50k stop** of `timestral_w4096_tau25_cw1` (1 / 0.025 / 0.25, tau 2.5). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8218 | 0.8510 | -0.0292 (better) | 0.5606 | 0.5958 | -0.0352 (better) |
| full (4,096) | 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8218 | 0.8418 | -0.0200 (better) | 0.5606 | 0.6157 | -0.0551 (better) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8573 | 0.8689 | -0.0116 (within noise) | 0.5857 | 0.6055 | -0.0198 (better) |
| 1,024 | 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8573 | 0.8554 | +0.0019 (within noise) | 0.5857 | 0.6162 | -0.0305 (better) |

Compared files: `results/run6/eval/50k/b4_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau03_cw1/eval/50k/b4_092c5df1/summary.txt` (score code 092c5df1), `results/run6/eval/50k/b4_c1024_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau03_cw1/eval/50k/b4_c1024_092c5df1/summary.txt` (score code 092c5df1).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k |
|---|---|---|---|---|---|
| 1 / 0.025 / 0.25, tau 2.5 | 0.8404 / 0.5891 | 0.8135 / 0.5593 | 0.8218 / 0.5606 | 0.8403 / 0.5778 | 0.8490 / 0.5805 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - |
| 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8572 / 0.5890 | 0.8229 / 0.5718 | 0.8418 / 0.6157 | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 1 / 0.025 / 0.25, tau 2.5: best stop so far 25k (0.8135); 50k: +0.0083 against 25k, no divergence; 75k: +0.0268 against 25k, diverges; 100k: +0.0355 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps): best stop so far 25k (0.8229); 50k: +0.0189 against 25k, diverges.
