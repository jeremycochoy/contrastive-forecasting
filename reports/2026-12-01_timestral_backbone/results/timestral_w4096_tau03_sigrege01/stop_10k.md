**10k stop**

| Context | GM-MASE new | GM-MASE ref | Diff | GM-CRPS new | GM-CRPS ref | Diff |
|---|---|---|---|---|---|---|
| full (4,096) | 0.8750 | 0.8614 | +0.0136 (within noise) | 0.5962 | 0.5918 | +0.0044 (within noise) |
| 1,024 | 0.8837 | 0.8773 | +0.0064 (within noise) | 0.6038 | 0.6048 | -0.0010 (within noise) |

Reference files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| new | 0.8750 / 0.5962 | - | - | - |
| reference | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- new: best stop so far 10k (0.8750); no stop at 50k or later yet.
- reference: best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
