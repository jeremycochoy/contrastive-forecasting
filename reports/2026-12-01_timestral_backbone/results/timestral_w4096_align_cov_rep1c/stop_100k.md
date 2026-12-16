**100k stop** of `timestral_w4096_align_cov_rep1c` (L_align with covariates, L_rep weight 1 with a constant positive). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8183 | - | - | 0.5611 | - | - |
| full (4,096) | L_align (baseline) | 0.8183 | - | - | 0.5611 | - | - |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8506 | - | - | 0.5849 | - | - |
| 1,024 | L_align (baseline) | 0.8506 | - | - | 0.5849 | - | - |

Compared files: none at this stop.

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k |
|---|---|---|---|---|---|
| L_align with covariates, L_rep weight 1 with a constant positive | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - |
| L_align (baseline) | 0.8287 / 0.5696 | 0.8010 / 0.5578 | 0.8143 / 0.5586 | 0.8158 / 0.5529 | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- L_align with covariates, L_rep weight 1 with a constant positive: best stop so far 75k (0.7954); 50k: +0.0000 against 50k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0229 against 75k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- L_align (baseline): best stop so far 25k (0.8010); 50k: +0.0133 against 25k, no divergence; 75k: +0.0148 against 25k, no divergence.

**Against the other runs at 100k** (`timestral_w4096_align_cov_rep1c`: full context 0.8183 / 0.5611, 1,024 0.8506 / 0.5849). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.

| Compared run | Full GM-MASE | Diff | Full GM-CRPS | Diff | 1,024 GM-MASE | Diff | 1,024 GM-CRPS | Diff |
|---|---|---|---|---|---|---|---|---|
| our best Timestral-5M training (`timestral_refs.csv`) | 0.7998 | +0.0185 (within noise) | 0.5407 | +0.0204 (worse) | - | - | - | - |
| `timestral_w4096_tau25_cw1` at 100k | 0.8490 | -0.0307 (better) | 0.5805 | -0.0194 (better) | 0.8795 | -0.0289 (better) | 0.6121 | -0.0272 (better) |
| `timestral_w4096_tau25_cw100` at 100k | 0.8088 | +0.0095 (within noise) | 0.5626 | -0.0015 (within noise) | 0.8362 | +0.0144 (within noise) | 0.5740 | +0.0109 (worse) |
| `timestral_w4096_tau25_cw20` at 100k | 0.7981 | +0.0202 (worse) | 0.5565 | +0.0046 (within noise) | 0.8416 | +0.0090 (within noise) | 0.5802 | +0.0047 (within noise) |
| `timestral_w4096_tau25_cw20_matched` at 100k | 0.8163 | +0.0020 (within noise) | 0.5606 | +0.0005 (within noise) | 0.8431 | +0.0075 (within noise) | 0.5828 | +0.0021 (within noise) |
| `timestral_w4096_tau25_cw20_matched_norep` at 100k | 0.8063 | +0.0120 (within noise) | 0.5553 | +0.0058 (within noise) | 0.8426 | +0.0080 (within noise) | 0.5760 | +0.0089 (within noise) |
| `timestral_w4096_tau25_cw20_matched_norep_dk025` at 100k | 0.8407 | -0.0224 (better) | 0.5744 | -0.0133 (better) | 0.8465 | +0.0041 (within noise) | 0.5818 | +0.0031 (within noise) |

**The 3 terms at each stop** (full context, GM-MASE / GM-CRPS, `scores.csv`). The last column is the 100k stop minus the 75k stop, the best earlier stop by GM-MASE.

| Term | 10k | 25k | 50k | 75k | 100k | Diff |
|---|---|---|---|---|---|---|
| all | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 | +0.0229 / +0.0127 |
| short | 0.7864 / 0.5751 | 0.7711 / 0.5684 | 0.7653 / 0.5642 | 0.7499 / 0.5594 | 0.7710 / 0.5706 | +0.0211 / +0.0112 |
| medium | 0.8586 / 0.5526 | 0.8578 / 0.5340 | 0.8481 / 0.5252 | 0.8431 / 0.5348 | 0.8706 / 0.5502 | +0.0275 / +0.0154 |
| long | 0.9012 / 0.5486 | 0.9102 / 0.5588 | 0.9036 / 0.5424 | 0.8755 / 0.5338 | 0.8989 / 0.5475 | +0.0234 / +0.0137 |
