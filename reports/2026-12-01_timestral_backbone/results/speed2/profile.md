# The profile of one training step, and the plan to match the Timestral speed (cf#513, 2026-12-14)

## Answer

- On the same RTX 5090, our L_align step takes 1,017 ms. The Timestral step takes 310 ms (window 32,768, 64 rows).
- Prototypes of 9 changes make the step of the next run 335 ms, not 1,059 ms. This is 3.0 steps/s, not 0.94. The equations stay the same, and the gradient gate passes.
- The 80,000 steps of the next run then take 7.4 h, not 23.5 h. With changes 2 to 7 only, they take 9.7 h.
- There is one condition. The new step needs 3.0 batches a second, and the Hub stream gave only 0.80 on cf-513s. The data path comes first.
- The prototypes are not in the repository. They are in `/home/jupyter/cf_runs/cf-513/profile` (`README.md`).

| Time of one step (ms) | L_align, real rows and covariates (the next run) | L_align, synthetic rows | Contrastive, synthetic rows |
|---|---|---|---|
| Now | 1,059 | 1,017 | 1,472 |
| With changes 2 to 7 | 438 | 500 | 642 |
| Plus change 8 (fused attention branch) | 411 | 475 | 615 |
| Plus change 9 (max-autotune) | 383 | 450 | 592 |
| Plus change 10 (packed rows) | **335** | no padding | no padding |

Timestral on the same GPU: 310 ms (window 32,768, 64 rows) and 247 ms (window 8,192, 256 rows). Its arms take 470 to 485 ms on an RTX 4090.

## The plan, in rank order

Each gain is a measurement on the RTX 5090 at 256 rows. The gate is |change − code| / |code| over all the gradients, on one batch. Its limit is the bf16 rounding of the code. This limit is 2.07e-2 for L_align, 1.71e-2 for the contrastive loss and 3.0e-2 for real rows.

| Rank | Change | Cause of the lost time | Gain (ms) | Gate | Patch name |
|---|---|---|---|---|---|
| 1 | More Hub reads in flight, or a local copy (`--data-root`) | One slow read stops the stream | 0.80 batches a second now | same batches | `head_lookahead.py` of the heads |
| 2 | Negatives of L_rep: float16 products, the keys in 2 parts, `times` in the same pass, no padded key | TF32 products have half the rate of float16 products. Each block of 32 anchors reads the 168 MB of keys 2 times | −388 real rows, −314 synthetic, −627 contrastive | 5.4e-3 | `mergedskip`, `merged` |
| 3 | Time attention on the kept keys only | The forecaster computes 1,024 x 1,024 scores for each row and head. The mask keeps 25 % of them | −95 | 1.5e-2 | `attn` |
| 4 | No gradient checkpoint, with `activation_memory_budget` 0.5 | 5 of the 6 forecaster layers run 2 times | −47 | 7.7e-3 | `nockpt,budget50` |
| 5 | SIGReg sums from 1 cosine and 1 sine for each value | The 17 knots are multiples of one step. The code computes 17 cosines and 17 sines | −43 | 6.4e-3 | `ecf2` |
| 6 | `.contiguous()` on the result of `variate_mask` | No fused kernel accepts the strides of this mask. Thus torch uses float32 products and keeps all the weights | −36 and −2.4 GB (covariates only) | 6.3e-3 | `vmask` |
| 7 | The last forecaster layer makes the query outputs only | No loss reads its context outputs | −17 | 1.6e-2, with 3 | `last` |
| 8 | 2 fused kernels around one matrix product for q, k, v and the gate | A forecaster layer has 20 element-wise kernels in the forward and 26 in the backward | −27 | in the full sets | `fused` (replaces `last`), `budget90` |
| 9 | `torch.compile` with `max-autotune-no-cudagraphs` | The matrix products and the element-wise kernels after them run apart | −18 to −28 | in the full sets | `maxauto` |
| 10 | Packed rows: short rows share one row of the model | 30 % of the patches of the next run are padding | −62 (real rows only) | in the full sets | `pack16` |

- Ranks 2 to 7 are small and independent. Implement them first: they give 438 ms for the next run.
- Rank 6 is one line of code. It is correct for the present code too.
- Rank 10 has a trap with rank 9. With the gather of the rows inside the compiled layers, 5 of 8 runs stopped with "misaligned address" during max-autotune. The probable cause: max-autotune times a fused kernel with random inputs, and the gather reads random addresses. With the gather as a separate operation (`take_op`), 3 of 3 runs passed.

## One decision for the user

A polynomial of degree 2 of the cosines can replace the exponential in the negatives of L_rep. Then the code computes no score of an anchor against a key, and this part takes 7 ms. The step takes 328 ms (L_align, synthetic rows) and 345 ms (contrastive).

This is an approximation, not the same equation. Thus it is not in the plan.

| Version of the negatives | Time (ms) | Gradient error of this term against float32: L_align 120k, tau 1 | The same: contrastive 75k, tau 2.5 |
|---|---|---|---|
| Now (TF32) | 442 | 1.2e-3 | 1.2e-3 |
| Change 2 (float16) | 136 | 1.0e-4 | 1.0e-4 |
| Polynomial of degree 2 | 7 | 8.1e-3 | 1.7e-3 |

- In the total gradient, its gate is 5.1e-3 (L_align) and 3.9e-3 (contrastive). A change of the size of the float32 rounding alone gives 4e-3 to 6e-3.
- The error is larger at the start of a run. On the contrastive run (tau 2.5), it is 3.6e-3 at step 250. It is 1.1e-3 at 1k and 5.4e-4 at 5k.

## What gives nothing

- **CUDA graphs:** the GPU waits only 0.7 % of our step. A step with 16 rows takes 44 ms in all, thus the launches are not the limit.
- **TF32 for the float32 products** (patch embedding, SIGReg projections): −10 ms, but it fails the gate of L_align (2.09e-2, limit 2.07e-2).
- **bf16 for the negatives:** the same time as float16, with an error 7 times larger (64 rows of 256 patches).
- **Fused AdamW, foreach EMA:** the optimizer and the EMA take 1.7 ms together.

## The data of the next run

The test used the Hub stream with `--covariates`: 204 real rows, 26 composite rows and 26 crossfade rows.

- The first batch came after 470 s. One read got no data for 120 s, then it failed and started again.
- The steps 2 to 46 had no wait. In the last 15 steps, 5 waits took 2 to 19 s each.
- At full speed, the stream gave 0.80 batches a second (17 MB/s, 21.6 MB for each batch). The new step needs 64 MB/s. A run of 80,000 steps reads 1.7 TB.
- The stream keeps 1 read in flight for each large family. `scripts/box/head_lookahead.py` keeps 4, and the batches stay the same bit for bit. Use it in the trainer. Measure the batches a second on the new box before the run starts.
- A local copy needs 924 GB of disk. cf-513s has 53 GB free.
- The padding is 30 % of the patches. The real patches of a batch fill 154 to 211 rows of 256 (61 batches).
- The synthetic rows are not a limit. They take 17 ms of one CPU thread for a step of the next run, and 69 ms for a step with synthetic rows only.

## The profile

The time of each part on the GPU, from CUDA events, with no profiler (24 steps, 44 steps for real rows).

| Part (ms) | L_align | Contrastive | L_align, real rows and covariates |
|---|---|---|---|
| Data wait | 0.0 | 0.0 | see above |
| Batch to the GPU, sign flip, mixup, input block | 4.0 | 4.0 | 4.5 |
| Student encoder: forward / backward | 41.1 / 79.3 | 41.2 / 79.5 | 43.7 / 81.9 |
| Teacher | 39.3 | 39.4 | 41.7 |
| Forecaster: forward / backward / recompute | 90.0 / 178.1 / 69.1 | 90.2 / 178.4 / 69.2 | 101.5 / 192.9 / 74.6 |
| Negatives, series family | 441.8 | 884.5 | 442.0 |
| Negatives, other families, and the rest of the loss term | 5.5 | 10.9 | 5.4 |
| Parts for the CSV | 0 | 2.3 | 0 |
| Backward of this loss term | 7.6 | 15.4 | 7.6 |
| L_align: forward / backward | 1.1 / 2.8 | none | 1.1 / 2.8 |
| SIGReg of e and h: forward / backward | 20.8 / 32.9 | 20.8 / 32.9 | 20.6 / 32.6 |
| Optimizer / EMA | 1.4 / 0.3 | 1.3 / 0.3 | 1.5 / 0.4 |
| **Step** | **1,017** | **1,472** | **1,059** with no data wait |
| GPU with no work (torch.profiler) | 0.7 % | 0.6 % | not measured |
| Peak memory, allocated / reserved (MiB) | 24,459 / 27,828 | 24,786 / 28,508 | 27,885 / 31,418 |

With all the changes, the next run needs 21,975 MiB allocated and 29,170 MiB reserved.

### The 15 largest kernels of the L_align step

| Kernel | ms | Calls |
|---|---|---|
| `_series_fwd`, the series negatives (Triton, TF32) | 442.4 | 1 |
| Memory-efficient attention, backward (`fmha_cutlassB_bf16`) | 75.9 | 12 |
| Memory-efficient attention, forward (`fmha_cutlassF_bf16`) | 47.8 | 23 |
| bf16 matrix product (`64x64_32x6_nn`), backward | 35.7 | 57 |
| bf16 matrix product (`64x64_32x6_tn`), forward | 30.3 | 51 |
| `_ecf_bwd`, the SIGReg sums | 29.6 | 2 |
| bf16 matrix product (`256x128_32x3_tn`), forward | 28.5 | 23 |
| bf16 matrix product (`128x256_32x3_tn`), forward | 27.9 | 56 |
| bf16 matrix product (`64x128_64x3_nt`), backward | 21.5 | 27 |
| `_ecf_fwd`, the SIGReg sums | 16.9 | 2 |
| Compiled: SwiGLU, backward, kernel 1 | 13.2 | 12 |
| Compiled: conv and RMSNorm, forward | 10.8 | 11 |
| Compiled: conv and RMSNorm, backward | 10.2 | 9 |
| Compiled: SwiGLU, backward, kernel 2 | 10.1 | 12 |
| bf16 matrix product (`128x64_64x4_nt`), backward | 9.1 | 36 |

In the contrastive step, `_series_fwd` takes 883 ms (2 calls). The other kernels are the same.

## The Timestral step on the same GPU

| Part (ms) | Window 32,768, 64 rows | Window 8,192, 256 rows |
|---|---|---|
| Data wait, forecast blocks, batch to the GPU | 3.6 | 3.7 |
| Input block, masks | 3.4 | 1.5 |
| Patch embedding: forward / backward | 0.4 / 0.7 | 0.5 / 0.7 |
| Transformer, 8 layers: forward / backward | 75.5 / 176.6 | 67.3 / 127.0 |
| Quantile head: forward / backward | 18.6 / 20.8 | 18.6 / 20.8 |
| Targets and pinball loss: forward / backward | 1.3 / 3.8 | 1.4 / 3.8 |
| Optimizer | 0.7 | 0.7 |
| **Step** | **310** | **247** |
| GPU with no work (torch.profiler) | 6.3 % | 4.3 % |
| Peak memory, allocated / reserved (MiB) | 18,455 / 19,588 | 18,148 / 20,328 |

Its 3 largest kernels at window 32,768:

- the attention backward (82.5 ms)
- `cumsum` in the quantile head (31.2 ms)
- the attention forward (25.7 ms).

**Why our step is slower:**

- Our step makes 60 TFLOP, and the Timestral step makes 8 TFLOP (`scripts/work.py`).
- 3 parts of our step are not in Timestral: the negatives (22 TFLOP), the teacher and SIGReg.
- Our model has 3.5 times the weights. Our patch has 16 values, not 32, thus a row has 2 times the tokens.

**A gain for Timestral:** its variate mask has the same fault as rank 6. With `.contiguous()`, its step goes from 247 to 216 ms at window 8,192. At 32,768, its fastest step goes from 306 to 294 ms.

## The gradient gate of the full sets

Each value is a mean of 4 batches with 96 rows of 8,192 values. The last line has 1 batch. The saves are L_align 120k and contrastive 75k.

| Set | Change against the code | Limit: code bf16 against fp32 | Change against fp32 |
|---|---|---|---|
| L_align, changes 2 to 9 | 1.84e-2 | 1.97e-2 | 1.89e-2 |
| Real rows, changes 2 to 9 | 1.40e-2 | 2.75e-2 | 2.56e-2 |
| Real rows, changes 2 to 8 and 10 | 1.38e-2 | 2.74e-2 | 2.69e-2 |
| Real rows, changes 2 to 10 | 1.36e-2 | 2.74e-2 | 2.66e-2 |
| Contrastive, changes 2 to 9 | 1.35e-2 | 1.71e-2 | 1.55e-2 |

- The L_align set passes with a small margin. In 1 of the 4 batches it is above the limit (1.79e-2, limit 1.68e-2).
- Each new step is as near to fp32 as the present code.

## Method and limits

- The box: cf-513s, RTX 5090, torch 2.9.1 with CUDA 13.0. Our code: `2aca8aa7` (the trainer files are those of `5642826f`). Timestral: `ee2a329`, with synthetic rows only.
- The compile warmup has 8 to 13 steps. The sets of changes have 7 to 25 measured steps.
- On this box, torch.profiler gives no GPU kernel without a forced CUPTI flush (`flush_cupti` in `prof_ours.py`).
- The measurement of the packed rows uses 4 real batches in a cycle, with no mixup.
- The prototypes accept one channel, width 320 and no DropKey.
- No training used the prototypes. Before the next run, make the pair run of the last speed round (`scripts/speed/run_pair.sh`).
- The first compile with max-autotune takes about 2 minutes for each count of packed rows. The counts are multiples of 16. My estimate is up to 8 counts in a run with the mixup.
- `activation_memory_budget` is a private setting of torch. Test it again after an update of torch.
