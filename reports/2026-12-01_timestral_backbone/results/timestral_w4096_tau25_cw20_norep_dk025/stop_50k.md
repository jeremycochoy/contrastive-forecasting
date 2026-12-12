**50k stop** of `timestral_w4096_tau25_cw20_norep_dk025` (20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8671 | 0.8510 | +0.0161 (within noise) | 0.5965 | 0.5958 | +0.0007 (within noise) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8671 | 0.8032 | +0.0639 (worse) | 0.5965 | 0.5527 | +0.0438 (worse) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8380 | 0.8689 | -0.0309 (better) | 0.5729 | 0.6055 | -0.0326 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8380 | 0.8391 | -0.0011 (within noise) | 0.5729 | 0.5735 | -0.0006 (within noise) |

Compared files: `results/run6/eval/50k/b4_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/50k/b4_3ca9ebd8/summary.txt` (score code 3ca9ebd8), `results/run6/eval/50k/b4_c1024_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/50k/b4_c1024_3ca9ebd8/summary.txt` (score code 3ca9ebd8).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k |
|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25 | 0.8300 / 0.5682 | 0.8025 / 0.5541 | 0.8671 / 0.5965 | - | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8201 / 0.5677 | 0.8015 / 0.5615 | 0.8032 / 0.5527 | 0.8149 / 0.5635 | 0.8407 / 0.5744 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8025); 50k: +0.0646 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8015); 50k: +0.0017 against 25k, no divergence; 75k: +0.0134 against 25k, no divergence; 100k: +0.0392 against 25k, diverges.
