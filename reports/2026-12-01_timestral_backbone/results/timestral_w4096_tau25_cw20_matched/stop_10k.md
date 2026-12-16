**10k stop** of `timestral_w4096_tau25_cw20_matched` (20 / 0.025 / 0.25, tau 2.5, matched negatives). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8342 | 0.8614 | -0.0272 (better) | 0.5664 | 0.5918 | -0.0254 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8342 | 0.8266 | +0.0076 (within noise) | 0.5664 | 0.5671 | -0.0007 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8611 | 0.8773 | -0.0162 (within noise) | 0.5905 | 0.6048 | -0.0143 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8611 | 0.8616 | -0.0005 (within noise) | 0.5905 | 0.5891 | +0.0014 (within noise) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_151f228f/summary.txt` (score code 151f228f), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_c1024_151f228f/summary.txt` (score code 151f228f).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k | 150k | 166k |
|---|---|---|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, matched negatives | 0.8342 / 0.5664 | 0.8001 / 0.5525 | 0.8184 / 0.5700 | 0.8140 / 0.5624 | 0.8163 / 0.5606 | 0.8282 / 0.5641 | 0.8159 / 0.5631 | 0.8217 / 0.5683 |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - | - | - |
| 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8266 / 0.5671 | 0.7910 / 0.5480 | 0.7992 / 0.5579 | 0.7880 / 0.5602 | 0.7981 / 0.5565 | 0.8116 / 0.5873 | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, matched negatives: best stop so far 25k (0.8001); 50k: +0.0183 against 25k, no divergence; 75k: +0.0139 against 25k, no divergence; 100k: +0.0162 against 25k, no divergence; 125k: +0.0281 against 25k, diverges; 150k: +0.0158 against 25k, no divergence; 166k: +0.0216 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps): best stop so far 75k (0.7880); 50k: +0.0082 against 25k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0101 against 75k, no divergence; 125k: +0.0236 against 75k, diverges.
