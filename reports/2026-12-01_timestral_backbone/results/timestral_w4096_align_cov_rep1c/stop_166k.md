**166k stop** of `timestral_w4096_align_cov_rep1c` (L_align with covariates, L_rep weight 1 with a constant positive). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8105 | - | - | 0.5561 | - | - |
| full (4,096) | L_align (baseline) | 0.8105 | - | - | 0.5561 | - | - |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8386 | - | - | 0.5712 | - | - |
| 1,024 | L_align (baseline) | 0.8386 | - | - | 0.5712 | - | - |

Compared files: none at this stop.

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k | 150k | 166k |
|---|---|---|---|---|---|---|---|---|
| L_align with covariates, L_rep weight 1 with a constant positive | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 | 0.8035 / 0.5512 | 0.8105 / 0.5549 | 0.8105 / 0.5561 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - | - | - |
| L_align (baseline) | 0.8287 / 0.5696 | 0.8010 / 0.5578 | 0.8143 / 0.5586 | 0.8158 / 0.5529 | - | - | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- L_align with covariates, L_rep weight 1 with a constant positive: best stop so far 75k (0.7954); 50k: +0.0000 against 50k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0229 against 75k, diverges; 125k: +0.0081 against 75k, no divergence; 150k: +0.0151 against 75k, no divergence; 166k: +0.0151 against 75k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- L_align (baseline): best stop so far 25k (0.8010); 50k: +0.0133 against 25k, no divergence; 75k: +0.0148 against 25k, no divergence.

**Against the other runs at 166k** (`timestral_w4096_align_cov_rep1c`: full context 0.8105 / 0.5561, 1,024 0.8386 / 0.5712). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS. Lower is better.

| Compared run | Full GM-MASE | Diff | Full GM-CRPS | Diff | 1,024 GM-MASE | Diff | 1,024 GM-CRPS | Diff |
|---|---|---|---|---|---|---|---|---|
| our best Timestral-5M training (`timestral_refs.csv`) | 0.7998 | +0.0107 (within noise) | 0.5407 | +0.0154 (worse) | - | - | - | - |
| `timestral_w4096_tau25_cw20_matched` at 166k | 0.8217 | -0.0112 (within noise) | 0.5683 | -0.0122 (better) | 0.8487 | -0.0101 (within noise) | 0.5866 | -0.0154 (better) |
| `timestral_w4096_tau25_cw20_matched_norep` at 166k | 0.8135 | -0.0030 (within noise) | 0.5575 | -0.0014 (within noise) | 0.8354 | +0.0032 (within noise) | 0.5811 | -0.0099 (within noise) |

**The 3 terms at each stop** (full context, GM-MASE / GM-CRPS, `scores.csv`). The last column is the 166k stop minus the 75k stop, the best earlier stop by GM-MASE.

| Term | 10k | 25k | 50k | 75k | 100k | 125k | 150k | 166k | Diff |
|---|---|---|---|---|---|---|---|---|---|
| all | 0.8255 / 0.5643 | 0.8180 / 0.5587 | 0.8111 / 0.5508 | 0.7954 / 0.5484 | 0.8183 / 0.5611 | 0.8035 / 0.5512 | 0.8105 / 0.5549 | 0.8105 / 0.5561 | +0.0151 / +0.0077 |
| short | 0.7864 / 0.5751 | 0.7711 / 0.5684 | 0.7653 / 0.5642 | 0.7499 / 0.5594 | 0.7710 / 0.5706 | 0.7599 / 0.5698 | 0.7649 / 0.5676 | 0.7675 / 0.5672 | +0.0176 / +0.0078 |
| medium | 0.8586 / 0.5526 | 0.8578 / 0.5340 | 0.8481 / 0.5252 | 0.8431 / 0.5348 | 0.8706 / 0.5502 | 0.8544 / 0.5328 | 0.8600 / 0.5395 | 0.8545 / 0.5426 | +0.0114 / +0.0078 |
| long | 0.9012 / 0.5486 | 0.9102 / 0.5588 | 0.9036 / 0.5424 | 0.8755 / 0.5338 | 0.8989 / 0.5475 | 0.8746 / 0.5229 | 0.8891 / 0.5377 | 0.8868 / 0.5414 | +0.0113 / +0.0076 |
