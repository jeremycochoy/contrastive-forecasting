**130k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` ([L9]: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with 9 encoder and 9 forecaster layers, muP based on [E] (`--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1`: the branch scale 6/9, no attention scale at width 256) and D2Z to 130k (`--steps 130000`), code df669ea0, the trainer on cf-513bd, the head and the scores on cf-513bg). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of df669ea0 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 130k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7959 / 0.5426 | 0.7717 / 0.5336 |
| 8,192 | 0.8014 / 0.5469 | 0.7807 / 0.5396 |
| 1,024 | 0.8460 / 0.5794 | 0.8574 / 0.5850 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 80k | GM-MASE | 0.7959 | 0.7717 | +0.0242 | worse |
| 32,768 | [E+Lrep] at 80k | GM-CRPS | 0.5426 | 0.5336 | +0.0090 | within noise |
| 8,192 | [E+Lrep] at 80k | GM-MASE | 0.8014 | 0.7807 | +0.0207 | worse |
| 8,192 | [E+Lrep] at 80k | GM-CRPS | 0.5469 | 0.5396 | +0.0073 | within noise |
| 1,024 | [E+Lrep] at 80k | GM-MASE | 0.8460 | 0.8574 | -0.0114 | within noise |
| 1,024 | [E+Lrep] at 80k | GM-CRPS | 0.5794 | 0.5850 | -0.0056 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 130k, 32,768 | 0.7744 / 0.5716 | 0.8216 / 0.5158 | 0.8287 / 0.4980 |
| This run at 130k, 8,192 | 0.7751 / 0.5726 | 0.8316 / 0.5229 | 0.8431 / 0.5073 |
| This run at 130k, 1,024 | 0.7916 / 0.5830 | 0.9108 / 0.5851 | 0.9354 / 0.5646 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8355 / 0.5660, 20k 0.8061 / 0.5482, 40k 0.8030 / 0.5536, 80k 0.7985 / 0.5452.
