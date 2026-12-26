**80k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab10_dropout01` (row 10 of the L_align ablation: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--dropout 0.1` (code df669ea0: the fused attention kernel with dropout), the trainer on cf-513bc, the head and the scores on cf-513bc). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of df669ea0 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.8123 / 0.5505 | 0.7717 / 0.5336 |
| 8,192 | 0.8161 / 0.5549 | 0.7807 / 0.5396 |
| 1,024 | 0.8652 / 0.5896 | 0.8574 / 0.5850 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 80k | GM-MASE | 0.8123 | 0.7717 | +0.0406 | worse |
| 32,768 | [E+Lrep] at 80k | GM-CRPS | 0.5505 | 0.5336 | +0.0169 | worse |
| 8,192 | [E+Lrep] at 80k | GM-MASE | 0.8161 | 0.7807 | +0.0354 | worse |
| 8,192 | [E+Lrep] at 80k | GM-CRPS | 0.5549 | 0.5396 | +0.0153 | worse |
| 1,024 | [E+Lrep] at 80k | GM-MASE | 0.8652 | 0.8574 | +0.0078 | within noise |
| 1,024 | [E+Lrep] at 80k | GM-CRPS | 0.5896 | 0.5850 | +0.0046 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7997 / 0.5851 | 0.8232 / 0.5181 | 0.8348 / 0.4986 |
| This run at 80k, 8,192 | 0.7982 / 0.5848 | 0.8317 / 0.5252 | 0.8486 / 0.5108 |
| This run at 80k, 1,024 | 0.8131 / 0.5968 | 0.9291 / 0.5919 | 0.9481 / 0.5688 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8338 / 0.5675, 20k 0.8227 / 0.5612, 40k 0.8188 / 0.5526.
