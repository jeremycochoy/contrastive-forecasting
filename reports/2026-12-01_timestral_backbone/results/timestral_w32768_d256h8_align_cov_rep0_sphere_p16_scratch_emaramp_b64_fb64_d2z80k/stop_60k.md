**60k stop** of `timestral_w32768_d256h8_align_cov_rep0_sphere_p16_scratch_emaramp_b64_fb64_d2z80k` ([E] = [C] + the latent sphere: window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 16, width 256 (8 heads of 32), forecast blocks of 1 to 64 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0, the latent sphere (code f2c21236); the trainer on cf-513as, the head and the scores on cf-513ar (the shared head queue)). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: our runs, the Timestral decode (score.py of f2c21236; R32: 8090b8a0, the sphere runs: f2c21236, the same score.py for a backbone with no sphere); the Timestral runs, their own scores (score_runs_box of Timestral #25: the context 8,192 at each step, 32,768 and 1,024 at some steps). n/a: no score at this step.

| Context | This run at 60k | [C] (no sphere) at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|
| 32,768 | 0.7825 / 0.5382 | 0.7889 / 0.5536 | 0.7775 / 0.5354 | n/a |
| 8,192 | 0.7896 / 0.5443 | 0.7973 / 0.5591 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.8576 / 0.5858 | 0.8613 / 0.6022 | 0.8669 / 0.5915 | 0.8528 / 0.5790 |

This run minus the reference at the same context (32,768, 8,192 and 1,024). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | [C] (no sphere) at 60k | GM-MASE | 0.7825 | 0.7889 | -0.0064 | within noise |
| 32,768 | [C] (no sphere) at 60k | GM-CRPS | 0.5382 | 0.5536 | -0.0154 | better |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7825 | 0.7775 | +0.0050 | within noise |
| 32,768 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5382 | 0.5354 | +0.0028 | within noise |
| 8,192 | [C] (no sphere) at 60k | GM-MASE | 0.7896 | 0.7973 | -0.0077 | within noise |
| 8,192 | [C] (no sphere) at 60k | GM-CRPS | 0.5443 | 0.5591 | -0.0148 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.7896 | 0.7875 | +0.0021 | within noise |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5443 | 0.5424 | +0.0019 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.7896 | 0.7758 | +0.0138 | within noise |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5443 | 0.5316 | +0.0127 | worse |
| 1,024 | [C] (no sphere) at 60k | GM-MASE | 0.8576 | 0.8613 | -0.0037 | within noise |
| 1,024 | [C] (no sphere) at 60k | GM-CRPS | 0.5858 | 0.6022 | -0.0164 | better |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8576 | 0.8669 | -0.0093 | within noise |
| 1,024 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5858 | 0.5915 | -0.0057 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8576 | 0.8528 | +0.0048 | within noise |
| 1,024 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5858 | 0.5790 | +0.0068 | within noise |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.7918 / 0.5792 | 0.7648 / 0.4971 | 0.7761 / 0.4809 |
| This run at 60k, 8,192 | 0.7891 / 0.5783 | 0.7796 / 0.5074 | 0.8012 / 0.4978 |
| This run at 60k, 1,024 | 0.8110 / 0.5943 | 0.9167 / 0.5867 | 0.9288 / 0.5633 |
| [C] (no sphere) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| [C] (no sphere) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| [C] (no sphere) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 32,768 | 0.7841 / 0.5782 | 0.7595 / 0.4875 | 0.7784 / 0.4806 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 1,024 | 0.8140 / 0.6029 | 0.9324 / 0.5902 | 0.9505 / 0.5642 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 1,024 | 0.8048 / 0.5921 | 0.9123 / 0.5730 | 0.9277 / 0.5515 |

The full-context GM-MASE / GM-CRPS of the other scored stops of this run: 10k 0.8365 / 0.5872, 20k 0.8017 / 0.5502, 40k 0.7916 / 0.5501, 80k 0.7773 / 0.5364.
