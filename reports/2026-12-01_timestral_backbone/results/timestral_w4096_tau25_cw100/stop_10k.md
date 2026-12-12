**10k stop** of `timestral_w4096_tau25_cw100` (100 / 0.025 / 0.25, tau 2.5 (stopped at 145,140 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8371 | 0.8614 | -0.0243 (better) | 0.5776 | 0.5918 | -0.0142 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8371 | 0.8266 | +0.0105 (within noise) | 0.5776 | 0.5671 | +0.0105 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8750 | 0.8773 | -0.0023 (within noise) | 0.6012 | 0.6048 | -0.0036 (within noise) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8750 | 0.8616 | +0.0134 (within noise) | 0.6012 | 0.5891 | +0.0121 (worse) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_151f228f/summary.txt` (score code 151f228f), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_c1024_151f228f/summary.txt` (score code 151f228f).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k |
|---|---|---|---|---|---|---|
| 100 / 0.025 / 0.25, tau 2.5 (stopped at 145,140 steps) | 0.8371 / 0.5776 | 0.8169 / 0.5630 | 0.8162 / 0.5620 | 0.8221 / 0.5687 | 0.8088 / 0.5626 | 0.8116 / 0.5671 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - |
| 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8266 / 0.5671 | 0.7910 / 0.5480 | 0.7992 / 0.5579 | 0.7880 / 0.5602 | 0.7981 / 0.5565 | 0.8116 / 0.5873 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 100 / 0.025 / 0.25, tau 2.5 (stopped at 145,140 steps): best stop so far 100k (0.8088); 50k: +0.0000 against 50k, no divergence; 75k: +0.0059 against 50k, no divergence; 100k: +0.0000 against 100k, no divergence; 125k: +0.0028 against 100k, no divergence.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps): best stop so far 75k (0.7880); 50k: +0.0082 against 25k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0101 against 75k, no divergence; 125k: +0.0236 against 75k, diverges.
