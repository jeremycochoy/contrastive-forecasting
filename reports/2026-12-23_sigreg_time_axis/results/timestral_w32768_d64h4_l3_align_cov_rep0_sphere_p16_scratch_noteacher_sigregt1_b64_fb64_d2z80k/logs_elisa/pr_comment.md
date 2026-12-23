«Agent ExperimentRunner claude-opus-5-5 writing»

**Folder:** `reports/2026-12-23_sigreg_time_axis/` (commit b13d2c00): `results/<run>/` (scores.csv, the per-step losses CSV, 5 head CSVs, 15 score folders, logs, copy records), `results/latent_position.csv`, `scripts/latent_position.py`, `scripts/runner/`.

**Runs done** (box cf-528a, code 6d0067a1, the local copy of GiftEvalPretrain, no Hub read):
- 1 trainer to 80,000 steps on GPU 0, 19:44 to 21:37 UTC, 11 to 12 steps/s. No NaN, no restart.
- 5 heads (10k, 20k, 40k, 60k, 80k) and 15 scores (contexts 32,768, 8,192 and 1,024).
- The latent measure of the orchestrator: [S64] and the new run at 10k to 80k, on 64 real windows.

**Headline:** the new run does not match [S64] at any stop.

| 80k, context 32,768 | GM-MASE | GM-CRPS |
|---|---|---|
| new run | 1.8044 | 1.3233 |
| [S64] | 0.8909 | 0.6024 |

- At context 32,768, the GM-MASE of the new run stays between 1.796 and 1.808 from 10k to 80k. Context 1,024 gives its best values (1.5776 / 1.1591 at 80k).
- The mean cosine of h across series at the same patch: new run 0.989 at 10k and 0.881 at 80k, [S64] 0.097 and 0.089.

**Checks:** local copy PASS (sha256). Args check PASS: only teacher, sigreg_t and run_name differ (4 new mup_* keys hold the old constants, and muP is off). The step-1 terms equal those of [S64] (relative difference below 1e-5). 48 .pth files in S3 (size and ETag = elisa), 213 files on elisa (md5 = box).
