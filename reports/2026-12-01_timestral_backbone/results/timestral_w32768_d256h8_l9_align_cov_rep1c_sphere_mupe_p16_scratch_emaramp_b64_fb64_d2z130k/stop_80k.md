**80k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` ([L9]: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with 9 encoder and 9 forecaster layers, muP based on [E] (`--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1`: the branch scale 6/9, no attention scale at width 256) and D2Z to 130k (`--steps 130000`), code df669ea0, the trainer on cf-513bd, the head and the scores on cf-513bg). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of df669ea0 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 80k | [E+Lrep] at 80k |
|---|---|---|
| 32,768 | 0.7985 / 0.5452 | 0.7717 / 0.5336 |
| 8,192 | 0.8043 / 0.5498 | 0.7807 / 0.5396 |
| 1,024 | 0.8538 / 0.5820 | 0.8574 / 0.5850 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 80k | GM-MASE | 0.7985 | 0.7717 | +0.0268 | worse |
| 32,768 | [E+Lrep] at 80k | GM-CRPS | 0.5452 | 0.5336 | +0.0116 | worse |
| 8,192 | [E+Lrep] at 80k | GM-MASE | 0.8043 | 0.7807 | +0.0236 | worse |
| 8,192 | [E+Lrep] at 80k | GM-CRPS | 0.5498 | 0.5396 | +0.0102 | within noise |
| 1,024 | [E+Lrep] at 80k | GM-MASE | 0.8538 | 0.8574 | -0.0036 | within noise |
| 1,024 | [E+Lrep] at 80k | GM-CRPS | 0.5820 | 0.5850 | -0.0030 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 80k, 32,768 | 0.7851 / 0.5783 | 0.8105 / 0.5125 | 0.8224 / 0.4969 |
| This run at 80k, 8,192 | 0.7834 / 0.5776 | 0.8212 / 0.5199 | 0.8438 / 0.5107 |
| This run at 80k, 1,024 | 0.7996 / 0.5881 | 0.9152 / 0.5807 | 0.9456 / 0.5676 |
| [E+Lrep] at 80k, 32,768 | 0.7785 / 0.5721 | 0.7574 / 0.4941 | 0.7686 / 0.4803 |
| [E+Lrep] at 80k, 8,192 | 0.7792 / 0.5731 | 0.7732 / 0.5029 | 0.7920 / 0.4946 |
| [E+Lrep] at 80k, 1,024 | 0.8068 / 0.5912 | 0.9173 / 0.5876 | 0.9400 / 0.5664 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8355 / 0.5660, 20k 0.8061 / 0.5482, 40k 0.8030 / 0.5536.
