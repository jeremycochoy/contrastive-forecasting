**10k stop** of `timestral_w4096_tau25_cw20` (20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8266 | 0.8614 | -0.0348 (better) | 0.5671 | 0.5918 | -0.0247 (better) |
| full (4,096) | 1 / 0.025 / 0.25, tau 2.5 (stopped at 100,200 steps) | 0.8266 | 0.8404 | -0.0138 (within noise) | 0.5671 | 0.5891 | -0.0220 (better) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8616 | 0.8773 | -0.0157 (within noise) | 0.5891 | 0.6048 | -0.0157 (better) |
| 1,024 | 1 / 0.025 / 0.25, tau 2.5 (stopped at 100,200 steps) | 0.8616 | 0.8588 | +0.0028 (within noise) | 0.5891 | 0.6068 | -0.0177 (better) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw1/eval/10k/b4_731e47d3/summary.txt` (score code 731e47d3), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw1/eval/10k/b4_c1024_731e47d3/summary.txt` (score code 731e47d3).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k |
|---|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8266 / 0.5671 | 0.7910 / 0.5480 | 0.7992 / 0.5579 | 0.7880 / 0.5602 | 0.7981 / 0.5565 | 0.8116 / 0.5873 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - |
| 1 / 0.025 / 0.25, tau 2.5 (stopped at 100,200 steps) | 0.8404 / 0.5891 | 0.8135 / 0.5593 | 0.8218 / 0.5606 | 0.8403 / 0.5778 | 0.8490 / 0.5805 | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps): best stop so far 75k (0.7880); 50k: +0.0082 against 25k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0101 against 75k, no divergence; 125k: +0.0236 against 75k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 1 / 0.025 / 0.25, tau 2.5 (stopped at 100,200 steps): best stop so far 25k (0.8135); 50k: +0.0083 against 25k, no divergence; 75k: +0.0268 against 25k, diverges; 100k: +0.0355 against 25k, diverges.
