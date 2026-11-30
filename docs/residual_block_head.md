# `--head-arch resblock`: a head that reads one latent

Scripts: `train_forecasting_head.py` and `train_forecasting_heads_shared.py`
in `experiments/2026-04-13_gift-eval/scripts/`. Issue:
[#486](https://github.com/jeremycochoy/contrastive-forecasting/issues/486).

| Flag | Default | Effect |
|---|---|---|
| `--head-arch resblock` | `gru` | the residual block |
| `--head-hidden-dim N` | the backbone width H | the hidden width of the blocks |
| `--head-blocks N` | 1 | the residual blocks. The first N - 1 add to the latent |
| `--head-norm` | `none` | `layer`: a LayerNorm before each block, on its branch. `final`: the same, and the last LayerNorm is on the linear branch too. `sphere`: after each block that adds to the latent, the latent goes back to the norm √H |
| `--head-gated` | off | SwiGLU: the hidden units of each block are SiLU(hidden) times a linear gate |
| `--head-block-dropout P` | 0 | the dropout in each block |
| `--head-rollout-depth K` | 0 | also train on the K rolled copies of the latent |
| `--head-copy-share S` | the same weight for each copy | the weight of the copies 1 to K together in the loss. Copy 0 has the rest |
| `--head-seed S` | `--seed` | the seed of the init of the head |
| `--pass-rows N` | 128 | the windows of one backbone pass |
| `--pass-dtype` | `fp32` | `fp16`: the GRU, the attention, the FFN and the convolution of the frozen pass run in fp16 |

With these flags absent, each head trains as before, bit for bit.

## The head

`ResidualBlockQuantileHead` in `src/forecasting_head.py` is the residual
block of TimesFM in the other direction. One latent of width H gives 9
quantiles of 16 values:

```
out = output_layer(SiLU(hidden_layer(norm(x)))) + residual_layer(x)
```

With `--head-blocks N`, N - 1 blocks come before it. They add to the latent, as
the FFN layers of a transformer:

```
x = sphere(x + output_layer(SiLU(hidden_layer(norm(x)))))
```

By default there is no `norm` and no `sphere`. With `--head-norm layer`, `norm`
is a LayerNorm in each block, also the last one. With `--head-norm final`, the
`residual_layer` of the last block reads `norm(x)` too. With `--head-norm sphere`, the
latent goes back to the norm √H after each block that adds to it. The last
block has no sphere, so this flag needs 2 blocks or more.

The output at position t depends on the latent at position t only. The head
trains on the forecast latent f_t of the frozen backbone, and its target is
the normalised values of patch t + 1. A padded target is in no term.

## The rolled latents

In the eval, the head decodes the latents of the rollout. With K > 0 it also
trains on f^(1) .. f^(K): the forecaster applied to its own output, with the
normalised feedback of the eval. Copy j at position t decodes patch
t + 1 + j. The loss is the mean of the K + 1 pinball losses, and the loss CSV
gets one more column for each copy.

The K = 3 training uses the forecaster's own copies in place of the encoder
prefix, so it does not use the B4 rollout. The encoder prefix is the encoder
latents of the patches 0 to t. The rollout keeps it and adds one latent in each
step. A copy reads the previous copy in its place, as if each forecast latent
were the encoder latent of its patch (the fixed-point approximation). So one
pass gives a copy at all positions.

- Copy 0 is step 0 of the rollout. Copies 1, 2 and 3 are not steps 1, 2 and 3.
- On the trial backbone of #486, the difference is 9%, 14% and 17% of the norm
  of the step. The cosine of a copy and its step is 0.996, 0.990 and 0.984.
  These are means over 271 pairs of a GIFT-Eval context and a position t.
- A test gives the difference on a small backbone, and its cause.
- With no latent sphere, the norm of the feedback also differs. A copy takes
  the mean norm of its window, and the rollout takes that of its context.

## One backbone pass for several heads

A run with `--head-arch resblock`, or a linear head with
`--head-rollout-depth` or `--head-seed`, is a latent run (`src/latent_head.py`).
The shared trainer gives the latent runs of one backbone one copy of its
weights and one pass in each step. Each head then takes its step alone. It
takes the step of its solo run (bit for bit on the CPU).

- The rows of a step come from `--seed`: the stream, and the patch size and
  the split of a head bank. `--head-seed` moves the init only.
- Jobs on several backbones, and jobs of the other heads, can be in the same
  process.
- The GRU patch encoder takes the memory of a pass: 4.8 GiB for 256 windows
  of 1,024 values. So a step runs passes of `--pass-rows` windows.
- With `--pass-dtype fp16`, a pass of the width-320 backbone takes half the
  time (41 ms to 20 ms for 256 windows on a free RTX 4090). The latents change
  by 0.05%. The residual stream, the latents and the head stay in fp32.

A latent run trains the prediction branch alone. The trainer refuses it with
`--reconstruction`, `--mixed-rollout`, `--freq-family`, `--head-block-sizes`,
a head with a mask or a point head.

## The speed record

Each run writes `<run>_speed.json`: the steps per second, the wall time and
the number of heads in the process. In the shared trainer, `pass_seconds` and
`head_seconds` give the cost of one head alone: its backbone passes, and its
own steps. Their clock waits for the work of the GPU, for each kind of head,
and `clock_sync` is true. A solo run measures no parts: `pass_seconds`,
`head_seconds` and `clock_sync` are null. The eval logs its wall time.

With `--no-clock-sync`, the clock does not wait, and `clock_sync` is false. A
head then waits for the GPU when it reads its loss, so `head_seconds` gets the
time of the backbone pass. Only `seconds` and the sum of `pass_seconds` and
`head_seconds` are usable.

## The score

`eval_gift_eval_official.py` builds the head from its keys, alone or in the
head bank of a mean/std or a multi-patch backbone. Strategy B4 decodes each
rolled latent alone.
