**10k stop** of `timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_p16_scratch_emaramp_b64_fb64_d2z130k`: [L9] (an extra head job of the shared queue), the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with one change: `--encoder-layers 9 --forecaster-layers 9, muP, 130k steps`. 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the Timestral decode with score.py of df669ea0 for this run, and with score.py of f2c21236 for the reference. The head: train_head.py of f2c21236, D2Z 15k. n/a: no score at this step.

| Context | [L9] at 10k | [E+Lrep] at 10k |
|---|---|---|
| 32,768 | 0.8355 / 0.5660 | 0.8531 / 0.5836 |
| 8,192 | 0.8371 / 0.5649 | 0.8543 / 0.5841 |
| 1,024 | 0.9021 / 0.6041 | 0.9068 / 0.6173 |

[L9] minus [E+Lrep] at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Score | Row | Reference | Diff | Verdict |
|---|---|---|---|---|---|
| 32,768 | GM-MASE | 0.8355 | 0.8531 | -0.0176 | within noise |
| 32,768 | GM-CRPS | 0.5660 | 0.5836 | -0.0176 | better |
| 8,192 | GM-MASE | 0.8371 | 0.8543 | -0.0172 | within noise |
| 8,192 | GM-CRPS | 0.5649 | 0.5841 | -0.0192 | better |
| 1,024 | GM-MASE | 0.9021 | 0.9068 | -0.0047 | within noise |
| 1,024 | GM-CRPS | 0.6041 | 0.6173 | -0.0132 | better |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| [L9] at 10k, 32,768 | 0.8548 / 0.6123 | 0.8007 / 0.5147 | 0.8214 / 0.5065 |
| [L9] at 10k, 8,192 | 0.8522 / 0.6099 | 0.8059 / 0.5139 | 0.8298 / 0.5079 |
| [L9] at 10k, 1,024 | 0.8719 / 0.6241 | 0.9329 / 0.5877 | 0.9538 / 0.5704 |
| [E+Lrep] at 10k, 32,768 | 0.8737 / 0.6392 | 0.8207 / 0.5256 | 0.8331 / 0.5104 |
| [E+Lrep] at 10k, 8,192 | 0.8696 / 0.6374 | 0.8279 / 0.5281 | 0.8416 / 0.5140 |
| [E+Lrep] at 10k, 1,024 | 0.8818 / 0.6462 | 0.9311 / 0.5898 | 0.9503 / 0.5731 |
