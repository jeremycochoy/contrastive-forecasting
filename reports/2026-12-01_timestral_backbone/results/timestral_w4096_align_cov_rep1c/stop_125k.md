**125k stop** of `timestral_w4096_align_cov_rep1c` (L_align with covariates, L_rep weight 1 with a constant positive). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8035 | - | - | 0.5512 | - | - |
| full (4,096) | L_align (baseline) | 0.8035 | - | - | 0.5512 | - | - |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8276 | - | - | 0.5736 | - | - |
| 1,024 | L_align (baseline) | 0.8276 | - | - | 0.5736 | - | - |

Compared files: none at this stop.

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k |
|---|---|---|---|---|---|---|
| L_align with covariates, L_rep weight 1 with a constant positive | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 | 0.8035 / 0.5512 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - |
| L_align (baseline) | 0.8287 / 0.5696 | 0.8010 / 0.5578 | 0.8143 / 0.5586 | 0.8158 / 0.5529 | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- L_align with covariates, L_rep weight 1 with a constant positive: best stop so far 75k (0.7954); 50k: +0.0000 against 50k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0229 against 75k, diverges; 125k: +0.0081 against 75k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- L_align (baseline): best stop so far 25k (0.8010); 50k: +0.0133 against 25k, no divergence; 75k: +0.0148 against 25k, no divergence.

**Against the other runs at 125k** (`timestral_w4096_align_cov_rep1c`: full context 0.8035 / 0.5512, 1,024 0.8276 / 0.5736). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.

| Compared run | Full GM-MASE | Diff | Full GM-CRPS | Diff | 1,024 GM-MASE | Diff | 1,024 GM-CRPS | Diff |
|---|---|---|---|---|---|---|---|---|
| our best Timestral-5M training (`timestral_refs.csv`) | 0.7998 | +0.0037 (within noise) | 0.5407 | +0.0105 (within noise) | - | - | - | - |
| `timestral_w4096_tau25_cw100` at 125k | 0.8116 | -0.0081 (within noise) | 0.5671 | -0.0159 (better) | 0.8342 | -0.0066 (within noise) | 0.5835 | -0.0099 (within noise) |
| `timestral_w4096_tau25_cw20` at 125k | 0.8116 | -0.0081 (within noise) | 0.5873 | -0.0361 (better) | 0.8398 | -0.0122 (within noise) | 0.5993 | -0.0257 (better) |
| `timestral_w4096_tau25_cw20_matched` at 125k | 0.8282 | -0.0247 (better) | 0.5641 | -0.0129 (better) | 0.8499 | -0.0223 (better) | 0.5875 | -0.0139 (better) |
| `timestral_w4096_tau25_cw20_matched_norep` at 125k | 0.8069 | -0.0034 (within noise) | 0.5527 | -0.0015 (within noise) | 0.8336 | -0.0060 (within noise) | 0.5718 | +0.0018 (within noise) |

**The 3 terms at each stop** (full context, GM-MASE / GM-CRPS, `scores.csv`). The last column is the 125k stop minus the 75k stop, the best earlier stop by GM-MASE.

| Term | 10k | 25k | 50k | 75k | 100k | 125k | Diff |
|---|---|---|---|---|---|---|---|
| all | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 | 0.8035 / 0.5512 | +0.0081 / +0.0028 |
| short | 0.7864 / 0.5751 | 0.7711 / 0.5684 | 0.7653 / 0.5642 | 0.7499 / 0.5594 | 0.7710 / 0.5706 | 0.7599 / 0.5698 | +0.0100 / +0.0104 |
| medium | 0.8586 / 0.5526 | 0.8578 / 0.5340 | 0.8481 / 0.5252 | 0.8431 / 0.5348 | 0.8706 / 0.5502 | 0.8544 / 0.5328 | +0.0113 / -0.0020 |
| long | 0.9012 / 0.5486 | 0.9102 / 0.5588 | 0.9036 / 0.5424 | 0.8755 / 0.5338 | 0.8989 / 0.5475 | 0.8746 / 0.5229 | -0.0009 / -0.0109 |
