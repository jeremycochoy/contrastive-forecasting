**25k stop** of `timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth` (the contrastive loss 20 / 0.025 / 0.025 (contrastive loss / SIGReg on e / SIGReg on h), tau 2.5, matched negatives, no representation pair, synthetic rows only, window 8,192). Lower is better.

| Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|
| full (8,192) | 0.8762 | 0.5969 | 0.8364 / 0.6083 | 0.9241 / 0.5907 | 0.9383 / 0.5741 |
| 1,024 | 0.9326 | 0.6445 | 0.8547 / 0.6264 | 1.0457 / 0.6994 | 1.0453 / 0.6402 |

Against the synthetic run `timestral_w8192_align_rep1c_synth` (L_align, L_rep weight 1 with a constant positive, synthetic rows only, window 8,192) at 25k:

| Context | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| full (8,192) | 0.8608 | +0.0154 (within noise) | 0.5852 | +0.0117 (worse) |
| 1,024 | 0.9290 | +0.0036 (within noise) | 0.6354 | +0.0091 (within noise) |

Against the Timestral run `synthetic8h_const` (their `--context 8192`; `timestral_synthetic8h_const_scores.csv`), full context. Noise thresholds of our runs: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Timestral step | GM-MASE theirs | Diff (ours minus theirs) | GM-CRPS theirs | Diff |
|---|---|---|---|---|
| 20k | 0.9487 | -0.0725 (better) | 0.6579 | -0.0610 (better) |
| 30k | 0.9160 | -0.0398 (better) | 0.6379 | -0.0410 (better) |

Full context curve of the run (GM-MASE / GM-CRPS): 10k 0.8650 / 0.5986, 25k 0.8762 / 0.5969.

Divergence test (GM-MASE at 50k or later minus the best stop up to it, limit +0.0186): no stop at 50k or later yet.
