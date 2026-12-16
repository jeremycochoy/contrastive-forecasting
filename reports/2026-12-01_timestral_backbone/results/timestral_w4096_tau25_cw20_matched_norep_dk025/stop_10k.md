**10k stop** of `timestral_w4096_tau25_cw20_matched_norep_dk025` (20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8201 | 0.8614 | -0.0413 (better) | 0.5677 | 0.5918 | -0.0241 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 0.8201 | 0.8246 | -0.0045 (within noise) | 0.5677 | 0.5690 | -0.0013 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8521 | 0.8773 | -0.0252 (better) | 0.5868 | 0.6048 | -0.0180 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 0.8521 | 0.8508 | +0.0013 (within noise) | 0.5868 | 0.5867 | +0.0001 (within noise) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched_norep/eval/10k/b4_3ca9ebd8/summary.txt` (score code 3ca9ebd8), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched_norep/eval/10k/b4_c1024_3ca9ebd8/summary.txt` (score code 3ca9ebd8).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k |
|---|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8201 / 0.5677 | 0.8015 / 0.5615 | 0.8032 / 0.5527 | - | - | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair | 0.8246 / 0.5690 | 0.7890 / 0.5474 | 0.8055 / 0.5490 | 0.7991 / 0.5518 | 0.8063 / 0.5553 | 0.8069 / 0.5527 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8015); 50k: +0.0017 against 25k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair: best stop so far 25k (0.7890); 50k: +0.0165 against 25k, no divergence; 75k: +0.0101 against 25k, no divergence; 100k: +0.0173 against 25k, no divergence; 125k: +0.0179 against 25k, no divergence.
