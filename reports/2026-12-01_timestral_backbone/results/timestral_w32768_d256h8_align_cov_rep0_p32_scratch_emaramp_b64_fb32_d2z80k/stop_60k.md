**60k stop** of `timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k` (window 32,768, batch 64, 6 encoder and 6 forecaster layers, patch 32, width 256 (8 heads of 32), forecast blocks of 1 to 32 patches (1,024 values), from scratch, the EMA ramp, L_rep weight 0; the flags of the dark purple run `timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k` with `--patch 32 --forecast-block 32`). 97 configs, GM-MASE / GM-CRPS. Lower is better.

The decodes: the 3 runs of ours, the Timestral decode (score.py of e2c14843, `--decode timestral`); the Timestral runs, their own scores (score_runs_box of Timestral #25; the context 32,768 at 80k only).

| Context | This run at 60k | the dark purple run (patch 16, blocks of up to 1,024 values) at 60k | the patch-32 width-256 run (blocks of up to 4,096 values) at 60k | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k |
|---|---|---|---|---|---|
| 32,768 | 0.8286 / 0.5656 | 0.7889 / 0.5536 | 0.8692 / 0.6078 | n/a | n/a |
| 8,192 | 0.8352 / 0.5717 | 0.7973 / 0.5591 | 0.8784 / 0.6134 | 0.7875 / 0.5424 | 0.7758 / 0.5316 |
| 1,024 | 0.8659 / 0.5961 | 0.8613 / 0.6022 | 0.9221 / 0.6454 | n/a | n/a |

This run minus the reference at the same context (32,768 and 8,192). Noise thresholds: 0.0186 GM-MASE, 0.0105 GM-CRPS.

| Context | Reference | Score | Ours | Reference value | Diff | Verdict |
|---|---|---|---|---|---|---|
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 60k | GM-MASE | 0.8286 | 0.7889 | +0.0397 | worse |
| 32,768 | the dark purple run (patch 16, blocks of up to 1,024 values) at 60k | GM-CRPS | 0.5656 | 0.5536 | +0.0120 | worse |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 60k | GM-MASE | 0.8286 | 0.8692 | -0.0406 | better |
| 32,768 | the patch-32 width-256 run (blocks of up to 4,096 values) at 60k | GM-CRPS | 0.5656 | 0.6078 | -0.0422 | better |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 60k | GM-MASE | 0.8352 | 0.7973 | +0.0379 | worse |
| 8,192 | the dark purple run (patch 16, blocks of up to 1,024 values) at 60k | GM-CRPS | 0.5717 | 0.5591 | +0.0126 | worse |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 60k | GM-MASE | 0.8352 | 0.8784 | -0.0432 | better |
| 8,192 | the patch-32 width-256 run (blocks of up to 4,096 values) at 60k | GM-CRPS | 0.5717 | 0.6134 | -0.0417 | better |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-MASE | 0.8352 | 0.7875 | +0.0477 | worse |
| 8,192 | Timestral 32k (moirai_cov8h_d2z_32k) at 60k | GM-CRPS | 0.5717 | 0.5424 | +0.0293 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-MASE | 0.8352 | 0.7758 | +0.0594 | worse |
| 8,192 | Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k | GM-CRPS | 0.5717 | 0.5316 | +0.0401 | worse |

The terms (GM-MASE / GM-CRPS):

| Run and context | short | medium | long |
|---|---|---|---|
| This run at 60k, 32,768 | 0.8182 / 0.6020 | 0.8381 / 0.5323 | 0.8468 / 0.5105 |
| This run at 60k, 8,192 | 0.8174 / 0.6036 | 0.8525 / 0.5422 | 0.8660 / 0.5229 |
| This run at 60k, 1,024 | 0.8290 / 0.6127 | 0.9098 / 0.5880 | 0.9237 / 0.5622 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 60k, 32,768 | 0.7974 / 0.6082 | 0.7700 / 0.4951 | 0.7860 / 0.4838 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 60k, 8,192 | 0.7983 / 0.6083 | 0.7830 / 0.5032 | 0.8091 / 0.4981 |
| the dark purple run (patch 16, blocks of up to 1,024 values) at 60k, 1,024 | 0.8131 / 0.6237 | 0.9189 / 0.5869 | 0.9388 / 0.5639 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 60k, 32,768 | 0.8842 / 0.6762 | 0.8524 / 0.5412 | 0.8474 / 0.5160 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 60k, 8,192 | 0.8848 / 0.6774 | 0.8652 / 0.5473 | 0.8750 / 0.5303 |
| the patch-32 width-256 run (blocks of up to 4,096 values) at 60k, 1,024 | 0.8968 / 0.6890 | 0.9500 / 0.6020 | 0.9628 / 0.5830 |
| Timestral 32k (moirai_cov8h_d2z_32k) at 60k, 8,192 | 0.7848 / 0.5793 | 0.7782 / 0.4988 | 0.8042 / 0.4966 |
| Timestral 32k conv3 (moirai_cov8h_d2z_32k_conv3) at 60k, 8,192 | 0.7710 / 0.5646 | 0.7691 / 0.4916 | 0.7955 / 0.4908 |

The full-context GM-MASE at 60k minus the best earlier stop (40k, 0.8404): -0.0118, not above 0.0186.
