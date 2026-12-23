**40k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k` ([L9]: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with 9 encoder and 9 forecaster layers, muP based on [E] (`--mup true --mup-base-width 256 --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1`: the branch scale 6/9, no attention scale at width 256) and D2Z to 130k (`--steps 130000`), code df669ea0, the trainer on cf-513bd, the head and the scores on cf-513bg). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of df669ea0 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.8030 / 0.5536 | 0.7877 / 0.5478 |
| 8,192 | 0.8071 / 0.5558 | 0.7944 / 0.5522 |
| 1,024 | 0.8626 / 0.5917 | 0.8685 / 0.5960 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 40k | GM-MASE | 0.8030 | 0.7877 | +0.0153 | within noise |
| 32,768 | [E+Lrep] at 40k | GM-CRPS | 0.5536 | 0.5478 | +0.0058 | within noise |
| 8,192 | [E+Lrep] at 40k | GM-MASE | 0.8071 | 0.7944 | +0.0127 | within noise |
| 8,192 | [E+Lrep] at 40k | GM-CRPS | 0.5558 | 0.5522 | +0.0036 | within noise |
| 1,024 | [E+Lrep] at 40k | GM-MASE | 0.8626 | 0.8685 | -0.0059 | within noise |
| 1,024 | [E+Lrep] at 40k | GM-CRPS | 0.5917 | 0.5960 | -0.0043 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.8049 / 0.5941 | 0.7978 / 0.5139 | 0.8031 / 0.4958 |
| This run at 40k, 8,192 | 0.8029 / 0.5925 | 0.8049 / 0.5172 | 0.8205 / 0.5051 |
| This run at 40k, 1,024 | 0.8169 / 0.6046 | 0.9168 / 0.5860 | 0.9362 / 0.5643 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8355 / 0.5660, 20k 0.8061 / 0.5482.
