# Timestral (`moirai_cov8h_d2z`) against our `--arch timestral` run (`timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k`, code 3c5e53e4)

A read-only audit of 2026-12-16 (about 18:40 UTC). References: the released timestral package (a534bdb, `/home/jupyter/research_runs/timestral_official/timestral/src/timestral/`), timestral-reproduction ee2a329, our code 3c5e53e4. The audit checked each row in the code. The decisions of the user (2026-12-16, about 18:49 to 19:00 UTC) are in the last column.

| # | Difference | Timestral | Ours (3c5e53e4) | Decision of the user for the next runs |
|---|---|---|---|---|
| 1 | Patch | 32 values (256 patches in 8,192) | 16 values (512 patches) | patch 32 ("all the run from now need to use ptch 32") |
| 2 | Forecast blocks | 1 to 32 patches of 32 | 1 to 64 patches of 16 | follows the patch |
| 3 | Layers | one stack of 8 layers · variate attention in layers 4 and 8 | 6 + 6 (encoder + forecaster) · variate attention in layers 4, 8 and 12 | 8 + 8 ("if timestral has L layers, example L=8, then our run should do L+L") |
| 4 | Convolution before the time attention | none in the run `moirai_cov8h_d2z` | depthwise causal, kernel 3, all layers | keep ("timestral have it now. so its' fine") |
| 5 | Random sign flip of each row, each step | none | yes | keep, and Timestral adds it ("tell the timestral setup to add it !!") |
| 6 | Forward-filled missing values | not observed: out of the statistics, the input and the loss | used as real values | as Timestral |
| 7 | Leading zeros | a finite 0 is a value | every leading 0 is padding | as Timestral |
| 8 | Query tokens of a row that starts late | active and scored | turned off | as Timestral ("it shouldn't be switched off") |
| 9 | Precision, RoPE origin | bf16 autocast · RoPE from the first observed patch | mixed · RoPE from patch 0 | no change |
| 10 | Score: mirror average, clamp at 0, quantile cap, advancing frame | yes | none | mirror, clamp and cap as Timestral, and the anchor frame stays (our head trains in it) |
| 11 | Score: context per pass | 8,192 values | at most 448 latents (7,168 values) | as Timestral |
| 12 | Head | 1 residual block (792,576 parameters), trained with the backbone | 7 blocks + 1 (4,196,320 parameters), trained after the backbone, on real rows | no change (part of our method) |
| 13 | 2 stacks, latent loss, EMA teacher | none | yes | no change (part of our method) |
