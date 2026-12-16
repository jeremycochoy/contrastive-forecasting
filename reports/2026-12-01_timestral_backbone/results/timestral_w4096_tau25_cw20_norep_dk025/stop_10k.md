**10k stop** of `timestral_w4096_tau25_cw20_norep_dk025` (20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8300 | 0.8614 | -0.0314 (better) | 0.5682 | 0.5918 | -0.0236 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8300 | 0.8201 | +0.0099 (within noise) | 0.5682 | 0.5677 | +0.0005 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8564 | 0.8773 | -0.0209 (better) | 0.5863 | 0.6048 | -0.0185 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8564 | 0.8521 | +0.0043 (within noise) | 0.5863 | 0.5868 | -0.0005 (within noise) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/10k/b4_3ca9ebd8/summary.txt` (score code 3ca9ebd8), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/10k/b4_c1024_3ca9ebd8/summary.txt` (score code 3ca9ebd8).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k |
|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25 | 0.8300 / 0.5682 | - | - | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8201 / 0.5677 | 0.8015 / 0.5615 | 0.8032 / 0.5527 | 0.8149 / 0.5635 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25: best stop so far 10k (0.8300); no stop at 50k or later yet.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8015); 50k: +0.0017 against 25k, no divergence; 75k: +0.0134 against 25k, no divergence.
