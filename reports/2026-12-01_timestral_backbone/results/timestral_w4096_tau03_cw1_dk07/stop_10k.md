**10k stop** of `timestral_w4096_tau03_cw1_dk07` (1 / 0.025 / 0.25, tau 0.3, DropKey 0.7 (stopped at 50,200 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8521 | 0.8614 | -0.0093 (within noise) | 0.5916 | 0.5918 | -0.0002 (within noise) |
| full (4,096) | 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8521 | 0.8572 | -0.0051 (within noise) | 0.5916 | 0.5890 | +0.0026 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8750 | 0.8773 | -0.0023 (within noise) | 0.6023 | 0.6048 | -0.0025 (within noise) |
| 1,024 | 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8750 | 0.8698 | +0.0052 (within noise) | 0.6023 | 0.5975 | +0.0048 (within noise) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau03_cw1/eval/10k/b4_092c5df1/summary.txt` (score code 092c5df1), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau03_cw1/eval/10k/b4_c1024_092c5df1/summary.txt` (score code 092c5df1).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| 1 / 0.025 / 0.25, tau 0.3, DropKey 0.7 (stopped at 50,200 steps) | 0.8521 / 0.5916 | 0.8345 / 0.5762 | 0.8290 / 0.5797 | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |
| 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps) | 0.8572 / 0.5890 | 0.8229 / 0.5718 | 0.8418 / 0.6157 | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 1 / 0.025 / 0.25, tau 0.3, DropKey 0.7 (stopped at 50,200 steps): best stop so far 50k (0.8290); 50k: +0.0000 against 50k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 1 / 0.025 / 0.25, tau 0.3 (stopped at 55,000 steps): best stop so far 25k (0.8229); 50k: +0.0189 against 25k, diverges.
