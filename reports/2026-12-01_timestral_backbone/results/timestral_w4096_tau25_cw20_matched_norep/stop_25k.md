**25k stop** of `timestral_w4096_tau25_cw20_matched_norep` (20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.7890 | 0.8295 | -0.0405 (better) | 0.5474 | 0.5785 | -0.0311 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, matched negatives | 0.7890 | 0.8001 | -0.0111 (within noise) | 0.5474 | 0.5525 | -0.0051 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8276 | 0.8568 | -0.0292 (better) | 0.5732 | 0.5953 | -0.0221 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, matched negatives | 0.8276 | 0.8326 | -0.0050 (within noise) | 0.5732 | 0.5719 | +0.0013 (within noise) |

Compared files: `results/run6/eval/25k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched/eval/25k/b4_3ca9ebd8/summary.txt` (score code 3ca9ebd8), `results/run6/eval/25k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched/eval/25k/b4_c1024_3ca9ebd8/summary.txt` (score code 3ca9ebd8).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k | 150k | 166k |
|---|---|---|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 0.8246 / 0.5690 | 0.7890 / 0.5474 | 0.8055 / 0.5490 | 0.7991 / 0.5518 | 0.8063 / 0.5553 | 0.8069 / 0.5527 | 0.8090 / 0.5588 | 0.8135 / 0.5575 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - | - | - |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 0.8342 / 0.5664 | 0.8001 / 0.5525 | 0.8184 / 0.5700 | 0.8140 / 0.5624 | 0.8163 / 0.5606 | 0.8282 / 0.5641 | 0.8159 / 0.5631 | 0.8217 / 0.5683 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair: best stop so far 25k (0.7890); 50k: +0.0165 against 25k, no divergence; 75k: +0.0101 against 25k, no divergence; 100k: +0.0173 against 25k, no divergence; 125k: +0.0179 against 25k, no divergence; 150k: +0.0200 against 25k, diverges; 166k: +0.0245 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, matched negatives: best stop so far 25k (0.8001); 50k: +0.0183 against 25k, no divergence; 75k: +0.0139 against 25k, no divergence; 100k: +0.0162 against 25k, no divergence; 125k: +0.0281 against 25k, diverges; 150k: +0.0158 against 25k, no divergence; 166k: +0.0216 against 25k, diverges.
