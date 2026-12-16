The 5 configs of the orchestrator (2026-12-12), first: the Relative values (MASE / seasonal naive MASE) at the full context (rel_configs.py).

`timestral_w4096_tau25_cw20_norep_dk025`, Relative (MASE / seasonal naive MASE) at the full context:

| Config | 25k | 50k | 75k |
|---|---|---|---|
| m4_daily/D/short | 1.1229 | 2.4400 | 1.9649 |
| bizitobs_l2c/5T/short | 0.2910 | 0.6446 | 0.3237 |
| bizitobs_application/10S/short | 0.9575 | 2.2750 | 1.3497 |
| bizitobs_service/10S/short | 1.0095 | 1.9326 | 1.2937 |
| jena_weather/10T/short | 0.4120 | 0.6352 | 0.4762 |

`timestral_w4096_tau25_cw20_matched_norep_dk025`, Relative (MASE / seasonal naive MASE) at the full context:

| Config | 25k | 50k | 75k |
|---|---|---|---|
| m4_daily/D/short | 1.1872 | 1.1999 | 1.5229 |
| bizitobs_l2c/5T/short | 0.2965 | 0.2889 | 0.3170 |
| bizitobs_application/10S/short | 0.8862 | 0.9670 | 0.9607 |
| bizitobs_service/10S/short | 1.0500 | 1.0429 | 1.1501 |
| jena_weather/10T/short | 0.4172 | 0.4386 | 0.4853 |

The rule of the orchestrator for this stop: the full-context GM-MASE above 0.8211 (the 25k best 0.8025 + 0.0186) ends the run at its next save. It is 0.8261: the run ends at its 90k save.

**75k stop** of `timestral_w4096_tau25_cw20_norep_dk025` (20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25). Each run is named by its weights (contrastive loss / SIGReg on e / SIGReg on h) and its tau.

| Context | Compared run | GM-MASE run | GM-MASE compared | Diff | GM-CRPS run | GM-CRPS compared | Diff |
|---|---|---|---|---|---|---|---|
| full (4,096) | 4 / 1 / 1, tau 0.3 (reference) | 0.8261 | 0.8748 | -0.0487 (better) | 0.5693 | 0.5981 | -0.0288 (better) |
| full (4,096) | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8261 | 0.8149 | +0.0112 (within noise) | 0.5693 | 0.5635 | +0.0058 (within noise) |
| 1,024 | 4 / 1 / 1, tau 0.3 (reference) | 0.8378 | 0.8837 | -0.0459 (better) | 0.5755 | 0.6096 | -0.0341 (better) |
| 1,024 | 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8378 | 0.8569 | -0.0191 (better) | 0.5755 | 0.5750 | +0.0005 (within noise) |

Compared files: `results/run6/eval/75k/b4_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/75k/b4_3ca9ebd8/summary.txt` (score code 3ca9ebd8), `results/run6/eval/75k/b4_c1024_0ea3a758/summary.txt` (score code 0ea3a758), `results/timestral_w4096_tau25_cw20_matched_norep_dk025/eval/75k/b4_c1024_3ca9ebd8/summary.txt` (score code 3ca9ebd8).

Full context curves (GM-MASE / GM-CRPS):

| Run | 10k | 25k | 50k | 75k | 100k |
|---|---|---|---|---|---|
| 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25 | 0.8300 / 0.5682 | 0.8025 / 0.5541 | 0.8671 / 0.5965 | 0.8261 / 0.5693 | - |
| 4 / 1 / 1, tau 0.3 (reference) | 0.8614 / 0.5918 | 0.8295 / 0.5785 | 0.8510 / 0.5958 | 0.8748 / 0.5981 | - |
| 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25 | 0.8201 / 0.5677 | 0.8015 / 0.5615 | 0.8032 / 0.5527 | 0.8149 / 0.5635 | 0.8407 / 0.5744 |

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186):
- 20 / 0.025 / 0.25, tau 2.5, default negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8025); 50k: +0.0646 against 25k, diverges; 75k: +0.0236 against 25k, diverges.
- 4 / 1 / 1, tau 0.3 (reference): best stop so far 25k (0.8295); 50k: +0.0215 against 25k, diverges; 75k: +0.0453 against 25k, diverges.
- 20 / 0.025 / 0.25, tau 2.5, matched negatives, no representation pair, DropKey 0.25: best stop so far 25k (0.8015); 50k: +0.0017 against 25k, no divergence; 75k: +0.0134 against 25k, no divergence; 100k: +0.0392 against 25k, diverges.
