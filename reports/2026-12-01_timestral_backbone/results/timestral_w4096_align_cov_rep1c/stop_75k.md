**75k stop** of `timestral_w4096_align_cov_rep1c` (L_align with covariates, L_rep weight 1 with a constant positive). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.7954 | 0.8748 | -0.0794 (better) | 0.5484 | 0.5981 | -0.0497 (better) |
| full (4,096) | L_align (baseline) | 0.7954 | 0.8158 | -0.0204 (better) | 0.5484 | 0.5529 | -0.0045 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8277 | 0.8837 | -0.0560 (better) | 0.5783 | 0.6096 | -0.0313 (better) |
| 1,024 | L_align (baseline) | 0.8277 | 0.8366 | -0.0089 (within noise) | 0.5783 | 0.5743 | +0.0040 (within noise) |

Compared files: `results/run6/eval/75k/b4_0ea3a758/summary.txt` (score code 0ea3a758), `results/run5/eval/75k/b4_0ea3a758/summary.txt` (score code 0ea3a758), `results/run6/eval/75k/b4_c1024_0ea3a758/summary.txt` (score code 0ea3a758), `results/run5/eval/75k/b4_c1024_0ea3a758/summary.txt` (score code 0ea3a758).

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
