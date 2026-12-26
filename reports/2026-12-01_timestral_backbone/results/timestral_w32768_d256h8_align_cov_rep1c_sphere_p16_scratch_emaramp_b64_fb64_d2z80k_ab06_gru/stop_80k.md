**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru` (row 6 of the L_align ablation: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch-embedding gru` (code 3f352926: the GRU reads the missing-value flags), the trainer on cf-513bb, the head and the scores on cf-513bi). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 3f352926 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.9036 / 0.6372 | 0.7717 / 0.5336 |
| 8,192 | 0.9036 / 0.6343 | 0.7807 / 0.5396 |
| 1,024 | 0.9285 / 0.6493 | 0.8574 / 0.5850 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 80k | GM-MASE | 0.9036 | 0.7717 | +0.1319 | worse |
| 32,768 | [E+Lrep] at 80k | GM-CRPS | 0.6372 | 0.5336 | +0.1036 | worse |
| 8,192 | [E+Lrep] at 80k | GM-MASE | 0.9036 | 0.7807 | +0.1229 | worse |
| 8,192 | [E+Lrep] at 80k | GM-CRPS | 0.6343 | 0.5396 | +0.0947 | worse |
| 1,024 | [E+Lrep] at 80k | GM-MASE | 0.9285 | 0.8574 | +0.0711 | worse |
| 1,024 | [E+Lrep] at 80k | GM-CRPS | 0.6493 | 0.5850 | +0.0643 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.9109 / 0.6922 | 0.8908 / 0.5832 | 0.8976 / 0.5603 |
| This run at 80k, 8,192 | 0.9022 / 0.6839 | 0.8965 / 0.5830 | 0.9143 / 0.5666 |
| This run at 80k, 1,024 | 0.9018 / 0.6706 | 0.9586 / 0.6380 | 0.9707 / 0.6072 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8894 / 0.6114, 20k 0.8592 / 0.5911, 40k 0.9222 / 0.6566.
