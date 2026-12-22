**60k stop** of `timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([S64] = the recipe of run C at a small size: window 32,768, batch 64, 3 encoder and 3 forecaster layers, patch 16, width 64 (4 heads of 16), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the latent sphere: the context latents that the forecaster reads and its output f at the norm 16, after SIGReg; e and the query tokens not on the sphere; the trainer on elisa GPU 0 (the Hub stream) to its 20k save, then on cf-513ar (a resume from the 20k pair); the head and the scores on cf-513at, the head on the local copy of GiftEvalPretrain (`--data-root /workspace/gift`)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: this run, the Timestral decode with score.py of f2c21236 (train_head.py of f2c21236, D2Z 15k); run C: score.py of e2c14843, the Timestral decode; the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 at 80k only, 1,024 at 10k only). n/a: no score at this step.

| Context | This run at 60k | run C (no sphere) at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|
| 32,768 | 0.8981 / 0.6054 | 0.7889 / 0.5536 | 0.7775 / 0.5354 | n/a |
| 8,192 | 0.8975 / 0.6036 | 0.7973 / 0.5591 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.9567 / 0.6535 | 0.8613 / 0.6022 | 0.8669 / 0.5915 | 0.8528 / 0.5790 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | run C (no sphere) at 60k | GM-MASE | 0.8981 | 0.7889 | +0.1092 | worse |
| 32,768 | run C (no sphere) at 60k | GM-CRPS | 0.6054 | 0.5536 | +0.0518 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8981 | 0.7775 | +0.1206 | worse |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.6054 | 0.5354 | +0.0700 | worse |
| 8,192 | run C (no sphere) at 60k | GM-MASE | 0.8975 | 0.7973 | +0.1002 | worse |
| 8,192 | run C (no sphere) at 60k | GM-CRPS | 0.6036 | 0.5591 | +0.0445 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8975 | 0.7875 | +0.1100 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.6036 | 0.5424 | +0.0612 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8975 | 0.7758 | +0.1217 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.6036 | 0.5316 | +0.0720 | worse |
| 1,024 | run C (no sphere) at 60k | GM-MASE | 0.9567 | 0.8613 | +0.0954 | worse |
| 1,024 | run C (no sphere) at 60k | GM-CRPS | 0.6535 | 0.6022 | +0.0513 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.9567 | 0.8669 | +0.0898 | worse |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.6535 | 0.5915 | +0.0620 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.9567 | 0.8528 | +0.1039 | worse |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.6535 | 0.5790 | +0.0745 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.9052 / 0.6584 | 0.8838 / 0.5505 | 0.8938 / 0.5345 |
| This run at 60k, 8,192 | 0.8980 / 0.6541 | 0.8878 / 0.5489 | 0.9058 / 0.5377 |
| This run at 60k, 1,024 | 0.9233 / 0.6787 | 1.0016 / 0.6370 | 1.0029 / 0.6072 |
| run C (no sphere) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| run C (no sphere) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| run C (no sphere) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 32,768 | 0.7841 / 0.5782 | 0.7595 / 0.4875 | 0.7784 / 0.4806 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 1,024 | 0.8140 / 0.6029 | 0.9324 / 0.5902 | 0.9505 / 0.5642 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 1,024 | 0.8048 / 0.5921 | 0.9123 / 0.5730 | 0.9277 / 0.5515 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 1.0282 / 0.7015, 20k 0.9436 / 0.6499, 40k 0.8899 / 0.6049, 80k 0.8909 / 0.6024.
