**25k stop** of `timestral_w4096_align_cov_rep1c` (L_align with covariates, L_rep weight 1 with a constant positive). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8180 | 0.8295 | -0.0115 (within noise) | 0.5587 | 0.5785 | -0.0198 (better) |
| full (4,096) | L_align (baseline) | 0.8180 | 0.8010 | +0.0170 (within noise) | 0.5587 | 0.5578 | +0.0009 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8463 | 0.8568 | -0.0105 (within noise) | 0.5882 | 0.5953 | -0.0071 (within noise) |
| 1,024 | L_align (baseline) | 0.8463 | 0.8328 | +0.0135 (within noise) | 0.5882 | 0.5768 | +0.0114 (worse) |

Compared files: `results/run6/eval/25k/b4_76227923/summary.txt` (score code 76227923), `results/run5/eval/25k/b4_76227923/summary.txt` (score code 76227923), `results/run6/eval/25k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/run5/eval/25k/b4_c1024_76227923/summary.txt` (score code 76227923).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| L_align with covariates, L_rep weight 1 with a constant positive | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |
| L_align (baseline) | 0.8287 / 0.5696 | 0.8010 / 0.5578 | 0.8143 / 0.5586 | 0.8158 / 0.5529 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- L_align with covariates, L_rep weight 1 with a constant positive: best stop so far 75k (0.7954); 50k: +0.0000 against 50k, no divergence; 75k: +0.0000 against 75k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- L_align (baseline): best stop so far 25k (0.8010); 50k: +0.0133 against 25k, no divergence; 75k: +0.0148 against 25k, no divergence.
