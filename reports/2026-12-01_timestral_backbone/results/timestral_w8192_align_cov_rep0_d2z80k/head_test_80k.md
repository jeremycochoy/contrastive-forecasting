# The head test on the 80k save of the second stage with no L_rep (cf#513, 2026-12-15)

The order of the user (2026-12-15, about 20:55 UTC, through the orchestrator): a D2Z 15k head on the last save of the run most like the new one, to compare the 2 head recipes on one graph. The orchestrator picked this run (L_align, no L_rep), its 80k save.

**The answer: at the 80k save, the D2Z 15k head scores in the noise of the classic head.** With the same head recipe, the d192h8 run at 80k is in the noise of this run too.

## The 2 heads

The 2 heads read the same backbone (`timestral_w8192_align_cov_rep0_d2z80k_80k.pth`, md5 f1435e55b39d91d0ddf1cf6cb8b59fcf = its S3 ETag), with `train_head.py --head resblock --covariates`, 256 windows of 8,192 values, the head seed 20260722.

| Head | Rate schedule after the warmup of 1,000 steps | Steps | Code | Box | Rows | Time | Last loss |
|---|---|---|---|---|---|---|---|
| classic | cosine down to 0.1 of the rate (the recipe) | 30,000 | `04a7ce72` | cf-513y | the local copy | 1 h 19 min | 0.1424 |
| D2Z 15k | linear down to 0 (`--schedule linear --steps 15000`) | 15,000 | `384eda78` | cf-513v | the Hub, 4 chunks in flight | 1 h 39 min | 0.1505 |

The local copy gives the batches of the Hub stream. The 2 heads have about the same loss at step 1,000 (0.1345 and 0.1340), at the end of the warmup. The D2Z 15k head ran at 2.45 to 2.6 steps/s. The Hub read of cf-513v limits it (GPU use 39 %, peak 12,422 MiB).

## The scores (lower is better)

| Head | Context | GM-MASE | GM-CRPS | short GM-MASE / GM-CRPS | medium GM-MASE / GM-CRPS | long GM-MASE / GM-CRPS |
|---|---|---|---|---|---|---|
| classic | full (8,192) | 0.8155 | 0.5594 | 0.7873 / 0.5819 | 0.8407 / 0.5349 | 0.8676 / 0.5273 |
| D2Z 15k | full (8,192) | 0.8255 | 0.5660 | 0.8019 / 0.5916 | 0.8434 / 0.5372 | 0.8720 / 0.5311 |
| classic | 1,024 | 0.8499 | 0.5829 | 0.7911 / 0.5864 | 0.9174 / 0.5834 | 0.9497 / 0.5733 |
| D2Z 15k | 1,024 | 0.8605 | 0.5903 | 0.8058 / 0.5967 | 0.9213 / 0.5859 | 0.9545 / 0.5783 |

| Head minus classic | Full GM-MASE | Full GM-CRPS | 1,024 GM-MASE | 1,024 GM-CRPS |
|---|---|---|---|---|
| D2Z 15k | +0.0100 | +0.0066 | +0.0106 | +0.0074 |

## The same head recipe on the 2 runs at 80k

The 2 rows use the D2Z 15k head and the head and score code `384eda78`.

| Run at 80k | Full GM-MASE / GM-CRPS | 1,024 GM-MASE / GM-CRPS |
|---|---|---|
| d192h8 stage one (`timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k`) | 0.8370 / 0.5653 | 0.8671 / 0.5884 |
| this run | 0.8255 / 0.5660 | 0.8605 / 0.5903 |
| d192h8 minus this run | +0.0115 / -0.0007 | +0.0066 / -0.0019 |

The noise thresholds of our runs are 0.0186 GM-MASE and 0.0105 GM-CRPS. Each of the 8 differences above is less than its threshold. This is one save and one seed of each head.

## Files

- The head final in S3, md5 = its ETag: `manual/cf_runs/cf-513/timestral_w8192_align_cov_rep0_d2z80k/heads/timestral_w8192_align_cov_rep0_d2z80k_80k_resblock_d2z15k_final.pth` (bb9a7d21d3868e4be6f89adc014b3d8c).
- The test: `head_test_80k/` (the eval folders, the losses CSV, the logs, the nvidia-smi samples). The classic head: `stop_80k.md`, `eval/80k/`, `logs_cf-513y_80k/`.
- The scripts: `scripts/sigrege01/head_test_80k.sh` (on the box), `scripts/sigrege01/pull_head_test_80k.sh` (elisa).
