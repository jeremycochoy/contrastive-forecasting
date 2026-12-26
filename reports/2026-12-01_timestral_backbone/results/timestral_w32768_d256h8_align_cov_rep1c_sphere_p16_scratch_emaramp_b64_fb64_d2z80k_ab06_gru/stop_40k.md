**40k stop** of `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k_ab06_gru` (row 6 of the L_align ablation: the FLAGS of [E+Lrep] `timestral_w32768_d256h8_align_cov_rep1c_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch-embedding gru` (code 3f352926: the GRU reads the missing-value flags), the trainer on cf-513bb, the head and the scores on cf-513av). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of 3f352926 (the code of its trainer at this stop); [E+Lrep], the Timestral decode with score.py of f2c21236. n/a: no score at this step.

| Context | This run at 40k | [E+Lrep] at 40k |
|---|---|---|
| 32,768 | 0.9222 / 0.6566 | 0.7877 / 0.5478 |
| 8,192 | 0.9184 / 0.6533 | 0.7944 / 0.5522 |
| 1,024 | 0.9516 / 0.6842 | 0.8685 / 0.5960 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [E+Lrep] at 40k | GM-MASE | 0.9222 | 0.7877 | +0.1345 | worse |
| 32,768 | [E+Lrep] at 40k | GM-CRPS | 0.6566 | 0.5478 | +0.1088 | worse |
| 8,192 | [E+Lrep] at 40k | GM-MASE | 0.9184 | 0.7944 | +0.1240 | worse |
| 8,192 | [E+Lrep] at 40k | GM-CRPS | 0.6533 | 0.5522 | +0.1011 | worse |
| 1,024 | [E+Lrep] at 40k | GM-MASE | 0.9516 | 0.8685 | +0.0831 | worse |
| 1,024 | [E+Lrep] at 40k | GM-CRPS | 0.6842 | 0.5960 | +0.0882 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 40k, 32,768 | 0.9495 / 0.7295 | 0.8823 / 0.5803 | 0.8929 / 0.5637 |
| This run at 40k, 8,192 | 0.9391 / 0.7226 | 0.8811 / 0.5776 | 0.9028 / 0.5672 |
| This run at 40k, 1,024 | 0.9341 / 0.7244 | 0.9684 / 0.6590 | 0.9816 / 0.6116 |
| [E+Lrep] at 40k, 32,768 | 0.7961 / 0.5899 | 0.7704 / 0.5036 | 0.7832 / 0.4907 |
| [E+Lrep] at 40k, 8,192 | 0.7946 / 0.5888 | 0.7851 / 0.5127 | 0.8034 / 0.5027 |
| [E+Lrep] at 40k, 1,024 | 0.8208 / 0.6041 | 0.9281 / 0.5989 | 0.9421 / 0.5723 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8894 / 0.6114, 20k 0.8592 / 0.5911.
