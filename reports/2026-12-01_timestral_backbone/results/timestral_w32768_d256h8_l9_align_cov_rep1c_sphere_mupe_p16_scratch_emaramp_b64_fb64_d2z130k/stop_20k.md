**20k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` ([L9]: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with 9 encoder and 9 forecaster layers, muP based on [E] (`--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1`: the branch scale 6/9, no attention scale at width 256) and D2Z to 130k (`--steps 130000`), code df669ea0, the trainer on cf-513bd, the head and the scores on cf-513bc). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of df669ea0 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 20k | [E+Lrep] at 20k |
|---|---|---|
| 32,768 | 0.8061 / 0.5482 | 0.7982 / 0.5511 |
| 8,192 | 0.8118 / 0.5520 | 0.8055 / 0.5571 |
| 1,024 | 0.8693 / 0.5888 | 0.8768 / 0.5962 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 20k | GM-MASE | 0.8061 | 0.7982 | +0.0079 | within noise |
| 32,768 | [E+Lrep] at 20k | GM-CRPS | 0.5482 | 0.5511 | -0.0029 | within noise |
| 8,192 | [E+Lrep] at 20k | GM-MASE | 0.8118 | 0.8055 | +0.0063 | within noise |
| 8,192 | [E+Lrep] at 20k | GM-CRPS | 0.5520 | 0.5571 | -0.0051 | within noise |
| 1,024 | [E+Lrep] at 20k | GM-MASE | 0.8693 | 0.8768 | -0.0075 | within noise |
| 1,024 | [E+Lrep] at 20k | GM-CRPS | 0.5888 | 0.5962 | -0.0074 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 20k, 32,768 | 0.8149 / 0.5920 | 0.7873 / 0.5013 | 0.8020 / 0.4902 |
| This run at 20k, 8,192 | 0.8137 / 0.5914 | 0.7980 / 0.5069 | 0.8207 / 0.5018 |
| This run at 20k, 1,024 | 0.8271 / 0.6040 | 0.9144 / 0.5771 | 0.9414 / 0.5617 |
| [E+Lrep] at 20k, 32,768 | 0.8103 / 0.5937 | 0.7761 / 0.5063 | 0.7893 / 0.4937 |
| [E+Lrep] at 20k, 8,192 | 0.8098 / 0.5942 | 0.7891 / 0.5161 | 0.8110 / 0.5081 |
| [E+Lrep] at 20k, 1,024 | 0.8348 / 0.6105 | 0.9278 / 0.5862 | 0.9420 / 0.5696 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8355 / 0.5660.
