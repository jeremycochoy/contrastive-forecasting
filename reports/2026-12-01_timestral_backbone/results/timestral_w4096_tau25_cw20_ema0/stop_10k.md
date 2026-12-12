**10k stop** of `timestral_w4096_tau25_cw20_ema0` (20 / 0.025 / 0.25, tau 2.5, no teacher (stopped at 43,111 steps)). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 1.4902 | 0.8614 | +0.6288 (worse) | 1.0542 | 0.5918 | +0.4624 (worse) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 1.4902 | 0.8266 | +0.6636 (worse) | 1.0542 | 0.5671 | +0.4871 (worse) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, constant EMA (stopped at 53,508 steps) | 1.4902 | 0.8256 | +0.6646 (worse) | 1.0542 | 0.5669 | +0.4873 (worse) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 1.4354 | 0.8773 | +0.5581 (worse) | 0.9985 | 0.6048 | +0.3937 (worse) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 1.4354 | 0.8616 | +0.5738 (worse) | 0.9985 | 0.5891 | +0.4094 (worse) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, constant EMA (stopped at 53,508 steps) | 1.4354 | 0.8617 | +0.5737 (worse) | 0.9985 | 0.5886 | +0.4099 (worse) |

Compared files: `results/run6/eval/10k/b4_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_151f228f/summary.txt` (score code 151f228f), `results/timestral_w4096_tau25_cw20_ema_const/eval/10k/b4_f12494bc/summary.txt` (score code f12494bc), `results/run6/eval/10k/b4_c1024_76227923/summary.txt` (score code 76227923), `results/timestral_w4096_tau25_cw20/eval/10k/b4_c1024_151f228f/summary.txt` (score code 151f228f), `results/timestral_w4096_tau25_cw20_ema_const/eval/10k/b4_c1024_f12494bc/summary.txt` (score code f12494bc).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k | 125k |
|---|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, no teacher (stopped at 43,111 steps) | 1.4902 / 1.0542 | 1.6220 / 1.1157 | - | - | - | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - | - |
| 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps) | 0.8266 / 0.5671 | 0.7910 / 0.5480 | 0.7992 / 0.5579 | 0.7880 / 0.5602 | 0.7981 / 0.5565 | 0.8116 / 0.5873 |
| 20 / 0.025 / 0.25, tau 2.5, constant EMA (stopped at 53,508 steps) | 0.8256 / 0.5669 | 0.7946 / 0.5486 | 0.8030 / 0.5570 | - | - | - |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, no teacher (stopped at 43,111 steps): best stop so far 10k (1.4902); no stop at 50k or later yet.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5 (stopped at 145,200 steps): best stop so far 75k (0.7880); 50k: +0.0082 against 25k, no divergence; 75k: +0.0000 against 75k, no divergence; 100k: +0.0101 against 75k, no divergence; 125k: +0.0236 against 75k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, constant EMA (stopped at 53,508 steps): best stop so far 25k (0.7946); 50k: +0.0084 against 25k, no divergence.
