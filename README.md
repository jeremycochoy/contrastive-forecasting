# Contrastive Forecasting

This code trains the models of the paper *Don't Forecast the Noise: Latent-Space Pretraining for
Time-Series Foundation Models*. A small transformer reads a time series as patches. It learns to
forecast the latent of the next patch: an alignment loss, a contrastive loss on the latents, and
SIGReg. A forecast head then decodes the latents into values, and the GIFT-Eval benchmark gives the
scores.

| File | What it holds |
|---|---|
| `train.py` | the flags, the recipes, the training loop, the saves and the resume |
| `model.py` | the backbone: patch encoder, encoder, forecaster, EMA teacher, muP, and the Timestral backbone |
| `timestral_blocks.py` | the blocks of Timestral: the layer, RoPE, the query tokens, the 21 quantiles |
| `loss.py` | L_align, L_rep, the single contrastive loss, SIGReg, the pinball loss |
| `data.py` | the GiftEvalPretrain stream and the synthetic rows of a step |
| `train_head.py` | the forecast heads on a frozen backbone |
| `score.py` | the GIFT-Eval scores |
| `latents.py` | the latents of a backbone for a batch of windows: the last context token after each encoder layer, then h |
| `latent_metrics.py` | the measures of the latents: the spectrum, RankMe, the probes, CKA, the mutual kNN, the rotation fit |

On the branch `experiments`, the folders `experiments/`, `reports/`, `scripts/` and `docs/` hold the
records of the paper runs and their tools. Those runs used the old code, whose last version is commit
`ea755fc5`. Their scripts and their texts name the files and the flags of that code.

## Package age rule

Do not install a PyPI, npm, Cargo or Go package version that is less than 7 days old. A new release can contain malware.
Use this limit for each installation: `--uploaded-prior-to=P7D` with pip 26.1 or later, `exclude-newer = "7 days"` with uv, and `min-release-age=7` with npm 11.10 or later.
Stable Cargo and Go have no such setting. For each new or updated crate or Go module, the author checks its release date, and the reviewer refuses a version that is less than 7 days old.

## Install

```bash
pip install --uploaded-prior-to=P7D torch numpy pandas scipy pyarrow huggingface_hub gluonts
export HF_TOKEN=<a read token of Hugging Face>   # the stream reads Salesforce/GiftEvalPretrain
```

### A local copy of GiftEvalPretrain

With `--data-root <folder>`, the stream of `train.py` and `train_head.py` reads a local copy of the dataset.
Download the copy at the revision of the package index `gift_pretrain_index.json.gz`, in the high-performance
mode of Xet:

```bash
HF_XET_HIGH_PERFORMANCE=1 HF_TOKEN=<token> hf download Salesforce/GiftEvalPretrain --repo-type dataset \
  --revision 6830b624de7ed2b3d3e5b85bb6959d81dcc5d874 --local-dir <folder> --max-workers 8 \
  --exclude "*/cache-*.arrow"
```

On a rented machine of timestral-reproduction, this mode with 8 workers increased the download speed from
47 MB/s to 230 MB/s. The copy holds 924 GB. `--exclude` skips 6 cache files (51 GB) that the index does not
read. The byte offsets of the index are correct for this revision only.

## Train a backbone

`python3 train.py` trains the default recipe: our model (width 320, 6 encoder and 6 forecaster
layers) on the Timestral data mix, 166,000 steps at batch 256. A step holds 204 real rows, 26
composite rows and 26 crossfade rows. Since #513, all trainings have no DropKey and no time-scale
embedding. `--mix paper` sets the values of the paper runs again (DropKey 0.7, the learned
time-scale embedding), thus each paper command below trains the paper model.

| Model | Command |
|---|---|
| The default | `python3 train.py` |
| Our model of the paper (dark green) | `python3 train.py --mix paper` |
| The single contrastive loss, τ = 0.3 | `python3 train.py --loss contrastive` (the paper run: add `--mix paper`) |
| The Moirai-style baseline | `python3 train.py --loss values` (the paper run: add `--mix paper`) |
| A second seed | `--seed 20260521` |

The ablations of the paper: dark green and one change.

| Row | Change | Flags |
|---|---|---|
| 1 | no synthetic series | `--mix paper --arma-ratio 0` |
| 2 | no crossfade series | `--mix paper --triplets 0` |
| 3 | no mixup | `--mix paper --mixup-p 0` |
| 4 | instance normalisation | `--mix paper --norm instance` |
| 5 | no time-scale embedding | `--mix paper --time-scale-embedding zero` |
| 6 | the TimesFM patch embedding | `--mix paper --patch-embedding timesfm` |
| 7 | no latent sphere | `--mix paper --latent-sphere false` |
| 8 | no convolution | `--mix paper --conv-kernel 0` |
| 9 | no DropKey | `--mix paper --dropkey 0` |
| 10 | no dropout | `--mix paper --dropout 0` |
| 11 | no EMA teacher | `--mix paper --ema-tau 0` |
| 12 | no SIGReg on e | `--mix paper --sigreg-e 0` |
| 13 | no SIGReg on h | `--mix paper --sigreg-h 0` |
| 14 | no L_rep | `--mix paper --rep-weight 0` |
| 15 | L_align at distance 1 only | `--mix paper --horizons 1` |
| 16 | no EMA teacher and no L_rep | `--mix paper --ema-tau 0 --rep-weight 0` |
| 17 | no SIGReg | `--mix paper --sigreg-e 0 --sigreg-h 0` |

### The data mix

| `--mix` | The rows of a step |
|---|---|
| `timestral` (default) | real rows, then forked ARMA rows (`--arma-ratio`, 0), composite rows (`--composite-ratio`, 0.1) and crossfade rows (`--crossfade-ratio`, 0.1) that blend 2 rows of the step |
| `paper` | real rows, forked ARMA rows (`--arma-ratio`, 2/256) and crossfade triplets of real rows (`--triplets`, 1). Also `--dropkey 0.7 --time-scale-embedding learned`, the model of the paper runs |
| `real` | real rows only |

All our synthetic data: `--arma-ratio 0.1`. `--batch-size` counts every row of a step.

Synthetic rows only: when the shares of the synthetic rows fill the batch, a step has 0 real rows.
Then the stream does not start, and the run reads nothing from the Hub. The crossfade rows blend
the forked ARMA rows and the composite rows of their step. Shares that do not fit in the batch stop
the run with an error. `--covariates` needs real rows. With 0 real rows, each row is a univariate
target, a series of its own: the flag changes nothing. Thus the run stops with an error.

The mix of the Timestral run `synthetic8h_const` (timestral-reproduction#25) gives 4 forked ARMA
rows, 126 composite rows and 126 crossfade rows of 256. At the same seed, a new run makes the rows of
timestral-reproduction, bit for bit (`tests/test_synthetic_only.py`). Our trainer is different in 2
parts, which come from the paper runs. It flips the sign of each row with p = 0.5, and its mixup
draws from the torch generator. This example trains L_align (L_rep weight 1, a constant positive)
on this mix, at 8,192 values. With `--seed 0`, the generators give the rows of `synthetic8h_const`:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant \
  --window 8192 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 0 \
  --steps 320000 --run-name <name>
```

### The flags

| Flag | Default | Effect |
|---|---|---|
| `--steps` | 166000 | the length of the run. The EMA ramp, the cosine and the linear decay follow it |
| `--batch-size`, `--seed` | 256, 20260520 | |
| `--loss` | `align` | `align`: 10 × L_align + 0.1 × L_rep + SIGReg. `contrastive`: the single contrastive loss, τ = 0.3. `values`: the Moirai-style recipe (below) |
| `--arch` | `ours` | the backbone. `timestral`: the blocks of Timestral ([below](#the-timestral-backbone)) |
| `--width`, `--encoder-layers`, `--forecaster-layers`, `--heads` | 320, 6, 6, 8 | the model (`values`: 384, 3, 3) |
| `--patch-embedding`, `--norm`, `--time-scale-embedding`, `--latent-sphere` | `gru`, `ewma`, `zero`, `true` | `--mix paper`: `learned` |
| `--conv-kernel`, `--dropkey`, `--dropout` | 3, 0, 0.1 | `--mix paper`: DropKey 0.7 |
| `--ema-tau` | 0.99995 | the EMA momentum, a linear ramp to 1 (`--ema-schedule`). 0: the teacher copies the student |
| `--ema-schedule` | `ramp` | `ramp`: the EMA momentum goes linearly from `--ema-tau` to 1 at the last step of `--steps`. At that step, the teacher stops changing. `constant`: the momentum stays at `--ema-tau` at each step. With `--ema-tau 0`, the momentum is 0 with each value: the teacher copies the student. The losses CSV logs the momentum of each step (`ema_tau`). `--loss values` has no teacher and refuses this flag. Example: `python3 train.py --loss contrastive --ema-schedule constant` |
| `--align-weight` | 10 (`align`), 0 (`contrastive`) | the weight of L_align at each horizon. Above 0 with `--loss contrastive`, the loss adds L_align. The pooled term of `--query-tokens` has 4 times this weight |
| `--lambda` | off | a float above 0 and below 1: the share of SIGReg in the loss (#528). The loss is λ × (the SIGReg terms at their weights) + (1 − λ) × L_align. Thus the weight of L_align is 1 − λ, and λ multiplies the weight of each SIGReg term (`--sigreg-e`, `--sigreg-h`, `--sigreg-t`, `--sigreg-batch`, `--sigreg-residual`, `--sigreg-f-t`, `--sigreg-f-batch`). With the SIGReg weights at 1, `--lambda 0.5` gives half the loss of `--align-weight 0.25`, and `--lambda 0.0243902` (1/41) gives the loss of the default weights (40 × L_align) divided by 41. A constant factor of the loss changes almost nothing in the steps of AdamW: only its epsilon reads the size of the gradient. It needs `--loss align`, `--rep-weight 0` and `--query-tokens`, and refuses `--align-weight`. Example: `python3 train.py --arch timestral --query-tokens --teacher none --rep-weight 0 --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1 --lambda 0.1` |
| `--rep-weight` | 0.1 | the weight of L_rep (`--loss align` only) |
| `--rep-positive` | `pair` | `--loss align` with a weight of L_rep above 0. `pair`: the positive of L_rep is the cosine of (h_t, h^T_t). `constant`: the positive cosine is 1, with no gradient. Thus L_rep = log(e^(1/τ) + the sum of the negatives) - 1/τ: it pushes the negatives only, and it is 0 or more. Example: `python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant` |
| `--sigreg-e`, `--sigreg-h` | 1, 1 | the weights of SIGReg on e and on h |
| `--teacher` | `ema` (`values`: no teacher) | `ema` or `none`. `ema`: the EMA teacher gives the targets of the latent losses, with a stop-gradient. `none` (#528): no teacher. The model has no copy of the student parts. A step has no EMA update and no teacher forward. The saves have no teacher weights, and the losses CSV has no `ema_tau`. L_align = 2 - 2 cos(f_t, h_{t+1}) reads the student latent h of the same forward. It has no stop-gradient: its gradient goes into f_t and into h_{t+1}. `none` refuses `--ema-tau`, `--ema-schedule`, `--loss contrastive`, `--loss values` and a weight of L_rep above 0 (give `--rep-weight 0`). Each of them stops the run with an error before its first step. A `--resume` or an `--init-from` needs a save with the same `--teacher` |
| `--sigreg-t` | 0 | a float: the weight of SIGReg of h on the time axis (#528). 0: off, with no random draw. For each row and channel, the real latents of h are the samples of one statistic of SIGReg. The real latents and the statistic are those of `--sigreg-h`: 1,024 projections, 17 knots, the target N(0, 1/K). The term is the mean of the statistics over the rows and channels with 2 real latents or more. A row with less has no term. The term reads the projections of SIGReg on h, thus it draws no random number of its own. With `--sigreg-h 0`, it draws its projections, one draw for each step. The losses CSV logs `sigreg_t`. Both values of `--teacher` accept it. With `--kernels fused` on a GPU, it calls `kernels.ecf` one time for each row and channel |
| `--sigreg-batch` | 0 | a float: the weight of SIGReg of h on the batch axis (#528). 0: off, with no random draw. For each patch, the real latents of h of all the rows and channels of the batch are the samples of one statistic of SIGReg. The real latents and the statistic are those of `--sigreg-h`: 1,024 projections, 17 knots, the target N(0, 1/K). The term is the mean of the statistics over the patches with 2 real latents or more. A patch with less has no term. The term reads the projections of SIGReg on h, thus it draws no random number of its own. With `--sigreg-h 0`, it draws its projections, one draw for each step. The losses CSV logs `sigreg_batch`. Both values of `--teacher` accept it. With `--kernels fused` on a GPU, it calls `kernels.ecf` one time for all the patches. A sample of N latents from the target gives a statistic of about 10.2 √K / N (1.3 for 64 latents of width 64), thus its values do not compare with those of `--sigreg-h` |
| `--sigreg-residual` | 0 | a float: the weight of SIGReg of the forecast residual on the batch axis (#528). 0: off, with no new pass and no random draw. r = sphere(h_{t+1}) - f_t, with f_t the forecast of h_{t+1} at the horizon 1: one more pass of the query tokens, with blocks of 1 patch and no gradient. Thus only the encoder gets the gradient of r. The forecaster reads h on the sphere and gives f on it, thus r does not change with the scale of h (with `--residual-before-sphere false`). The statistic and the axis are those of `--sigreg-batch`, with the target N(0, c/K) of `--residual-variance`. The real r are those of the anchors of L_align. The term reads the projections of SIGReg on h. The losses CSV logs `sigreg_residual`. It needs `--query-tokens` and `--latent-sphere true` |
| `--residual-variance` | 0.72 | c of `--sigreg-residual`: the variance of each coordinate of r, above 0. sphere(h) and f lie on the sphere of radius sqrt(K), thus each coordinate has a variance near 1, and c is a share of it. 0.72 is the mean of c at 80k of [S64] (0.65), [E+Lrep] (0.75) and [F+Lrep] (0.77), on the 64 windows of the latent check of #528. |
| `--residual-before-sphere` | `false` | `true` or `false`. `true`: r of `--sigreg-residual` compares h and f before the sphere of the forecaster (#528, Clean): r = h_{t+1} - f_t, with f_t the output of the RMSNorm of the forecaster. `false`: r = sphere(h_{t+1}) - f_t on the sphere. In the trained models of #513, f before the sphere has a mean square per coordinate of about 0.001, against about 1 for h: thus there r is almost h_{t+1}. The value of c with `true` is 0.95 (the mean of [S64], [E+Lrep] and [F+Lrep] at 80k): give it with `--residual-variance` |
| `--sigreg-f-t` | 0 | a float: the weight of SIGReg of f on the time axis (#528, Clean). 0: off. f: the query tokens of the training pass, before the sphere of the forecaster (the output of its RMSNorm), with their gradient. The real f are the forecasts of L_align. The statistic and the axis are those of `--sigreg-t`, with the target N(0, 1/K) of SIGReg on h. L_align reads f on the sphere, and the residual of `--sigreg-residual` reads f with no gradient: thus with no term on f, no loss reads the scale of f before the sphere. The term reads the projections of SIGReg on h. The losses CSV logs `sigreg_f_t`. It needs `--query-tokens` and `--latent-sphere true` |
| `--sigreg-f-batch` | 0 | a float: the weight of SIGReg of f on the batch axis (#528, Clean), as `--sigreg-f-t` with the statistic and the axis of `--sigreg-batch`. The losses CSV logs `sigreg_f_batch` |
| `--tau` | 0.3 (`contrastive`), 1 (`align`) | the temperature of the contrastive fraction and of L_rep. Above 0 |
| `--representation-pair` | `true` | `--loss contrastive` only. `true`: the representation pair (h_t, h^T_t) is in the numerator and in the denominator of the contrastive fraction. `false`: the fraction keeps the forecast pair as its only positive pair, and the negatives of all kept families. With `--ema-tau 0`, the teacher copies the student, thus the representation pair is at cosine 1: a constant term |
| `--forecast-negatives` | `forecasts-rows` | `--loss contrastive` only. The negatives of the forecast f_t (the f side) in the contrastive fraction. `forecasts-rows`: the next forecasts (`forecasts`) and the keys of the other rows at the same time (`rows`). `matched`: for each negative (h_{t+1}, h^T_x) of the h side, the negative (f_t, h^T_x). Thus f_t has the families `channels`, `times` and `series` of h_{t+1}. Its positive h^T_{t+1} is not a negative, but h^T_t is. The 2 sides then have as many negatives, except at the left padding. The numerator does not change. `matched` refuses `forecasts` and `rows` in `--negatives`. It runs the series family 2 times, thus a step is slower ([Speed](#speed)). Example: `python3 train.py --arch timestral --query-tokens --loss contrastive --forecast-negatives matched` |
| `--contrastive-weight` | 4 | `--loss contrastive --query-tokens`: the weight of the pooled contrastive term, the weight of the 4 horizons of our forecaster. `--contrastive-weight 1 --sigreg-e 0.25 --sigreg-h 0.25` gives the default loss divided by 4 |
| `--negatives` | all 5 | the negative families to keep, a list of `channels` (the other channels of the row), `times` (the other times of the series), `series` (each time of the other series), `forecasts` (the next forecasts), `rows` (the other rows at the same time). L_rep reads the first 3 |
| `--horizons` | 4 | our forecaster: the patches ahead that the loss forecasts. 1: the next patch only |
| `--horizon-weights` | `equal` | `equal`: each horizon has the weight 1. `halving`: horizon i has the weight 1/2^i, from i = 0. L_rep and SIGReg have no horizon |
| `--channels` | 1 | the windows (channels) of a row. `--batch-size` counts rows |
| `--lr`, `--warmup` | 1e-3, 10000 | a linear warmup from 0 to `--lr` at step `--warmup` |
| `--schedule` | `constant` (`values`: `cosine`) | the rate after the warmup. `constant`: `--lr` at each step. `cosine`: a cosine from `--lr` to 0 at the last step. `linear` (D2Z): a linear decay from `--lr` to 0 at the last step ([below](#the-linear-decay-of-the-rate)) |
| `--run-name`, `--save-dir`, `--save-every`, `--save-at`, `--log-every`, `--resume` | | the run |
| `--init-from` | | a save `<run>_<k>k.pth`: a new run starts at step 0 from all its weights. Only `--window` and `--forecast-block` can change ([below](#a-second-stage-from-a-save)) |
| `--reseed-gpu` | off | a `--resume` starts the generator of the GPU again from `--seed`. Without the flag, the generator continues from its state in the save ([below](#saves-and-resume)) |

`--loss values` is the value-space baseline of the paper: 5 patch sizes (8 to 128) with a value head
each, the pinball loss at each rollout depth, fp32, no muP, a gradient clip of 1, and a guard that
drops the rows of a step with a NaN or a gradient norm spike. It has no teacher and no latent loss,
so it refuses `--teacher`, `--ema-tau`, `--ema-schedule`, `--sigreg-e`, `--sigreg-h`, `--sigreg-t`,
`--sigreg-batch`, `--sigreg-residual`, `--residual-variance`, `--residual-before-sphere`,
`--sigreg-f-t`, `--sigreg-f-batch`, `--align-weight`, `--lambda`,
`--rep-weight`, `--contrastive-weight`, `--tau`, `--representation-pair`,
`--forecast-negatives`, `--negatives` and `--horizon-weights`.

### No teacher, and SIGReg on the time axis

`--teacher none --sigreg-t 1` trains with no EMA teacher and with SIGReg on the time axis, as in
LeJEPA (#528). No term reads a teacher: L_align compares the forecast of the student with the
latent of the student, with no stop-gradient. The loss of `--query-tokens`: 40 × L_align + SIGReg
on e + SIGReg on h + SIGReg on the time axis. The run of #528 is [S64] of #513 (3 + 3 layers,
width 64, 4 heads of 16), with the 2 flags in place of `--ema-schedule ramp`:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-t 1 --window 32768 \
  --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 \
  --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 \
  --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true \
  --run-name timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregt1_b64_fb64_d2z80k
```

### No teacher, and SIGReg of h on the batch axis

`--teacher none --sigreg-h 0 --sigreg-batch 1` trains with no EMA teacher, and with SIGReg of h on the batch axis in
place of SIGReg on h (#528). In LeJEPA, the samples of one statistic of SIGReg are the embeddings of the batch. Here, the
samples of one statistic are the latents of all the rows and channels at one patch. The loss of `--query-tokens`: 40 ×
L_align + SIGReg on e + SIGReg of h on the batch axis. The run of #528 is [S64] of #513, with the 3 flags in place of
`--ema-schedule ramp`:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-h 0 --sigreg-batch 1 \
  --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625 --crossfade-ratio 0.078125 \
  --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear --width 64 --heads 4 \
  --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true \
  --run-name timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregbatch1_b64_fb64_d2z80k
```

### No teacher, and SIGReg of the forecast residual

`--teacher none --sigreg-h 0 --sigreg-t 1 --sigreg-batch 1 --sigreg-residual 1` trains with no EMA teacher, with SIGReg
of h on the time axis and on the batch axis, and with SIGReg of the forecast residual (#528, runs 3 and 3b). A latent that only
gives the series and the position passes the 2 terms on h, and its forecast is exact. The residual term asks for a
part of h_{t+1} that the past does not give. The loss of `--query-tokens`: 40 × L_align + SIGReg on e + the 3 terms.
The run of #528 is [S64] of #513, with these flags in place of `--ema-schedule ramp`:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 0 --teacher none --sigreg-h 0 --sigreg-t 1 \
  --sigreg-batch 1 --sigreg-residual 1 --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 \
  --composite-ratio 0.0625 --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 \
  --schedule linear --width 64 --heads 4 --encoder-layers 3 --forecaster-layers 3 --patch 16 --forecast-block 64 \
  --late-queries off --latent-sphere true \
  --run-name timestral_w32768_d64h4_l3_align_cov_rep0_sphere_p16_scratch_noteacher_sigregh0_sigregt1_sigregbatch1_sigregres1_b64_fb64_d2z80k
```

### The linear decay of the rate

`--schedule linear` is D2Z. The source is Bergsma and others, "Straight to Zero: Why Linearly Decaying
the Learning Rate to Zero Works Best for LLMs", ICLR 2025 ([arXiv 2502.15938](https://arxiv.org/abs/2502.15938)).
With W = `--warmup` and T = `--steps`, the rate of a step s after W is `--lr` × (T - s) / (T - W).
Thus the rate is `--lr` at step W, `--lr` / 2 at the middle of the decay, and 0 at step T. The flag
`--linear-decay-to-zero` of timestral-reproduction gives the same decay. `--warmup` must be less than
`--steps`. A `--resume` needs the `--schedule`, `--steps`, `--lr` and `--warmup` of its save
([Saves and resume](#saves-and-resume)).

This example trains L_align on synthetic rows only ([The data mix](#the-data-mix)) for 80,000 steps.
The rate increases to 1e-3 at step 10,000, then it decreases to 0 at step 80,000:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant \
  --window 8192 --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875 --seed 0 \
  --steps 80000 --schedule linear --run-name timestral_w8192_align_rep1c_synth_d2z80k
```

### Horizons, channels and the mix of terms

The first 2 rows are runs of the paper (ablation row 15, and the τ = 0.3 model). The other values
have no run of the paper. Each value has its proof of parity with the code of the paper runs (PR
#508), except a subset of `--negatives`, `--representation-pair false` and `--forecast-negatives
matched`. `tests/test_negatives.py` and `tests/test_fraction.py` test them.

| Run | Command |
|---|---|
| 1 horizon: the next patch only | `python3 train.py --horizons 1` |
| 4 horizons, the single contrastive loss of τ = 0.3 | `python3 train.py --loss contrastive` |
| 32 horizons at the weights 1/2^i | `python3 train.py --horizons 32 --horizon-weights halving` (also with `--loss contrastive`) |
| 4 channels in a row, with the channel negatives (64 rows: 256 windows a step, as the default) | `python3 train.py --channels 4 --batch-size 64` |
| L_align added to the single contrastive loss | `python3 train.py --loss contrastive --align-weight 10` |
| The contrastive loss without the negatives of the other rows | `python3 train.py --loss contrastive --negatives channels,times,series,forecasts` |
| The contrastive loss without the representation pair, with a teacher that copies the student | `python3 train.py --loss contrastive --ema-tau 0 --representation-pair false` |
| The contrastive loss with the matched negatives of the forecast | `python3 train.py --loss contrastive --forecast-negatives matched` |

At 1 channel the family `channels` is empty.

### The Timestral backbone

`--arch timestral` puts the blocks of Timestral in our model. The patch encoder, the encoder (6
layers), the forecaster (6 layers), the EMA teacher, the losses and the data stay ours. The blocks
come from the code of Timestral (`timestral_blocks.py`, and `CausalNorm` and `PatchEmbedding` of
`model.py`). `reports/2026-12-01_timestral_backbone/scripts/parity.py` shows that each block gives
the output of the Timestral code.

- The input block: the mean and the standard deviation of the observed values up to the end of
  each patch, then the asinh. A patch gives its 16 values and 16 flags of the missing values to a
  residual block. No norm follows it. A value that is not observed gets 0 and the flag 1
  ([The values that are not observed](#the-values-that-are-not-observed)).
- A layer: RMSNorm, our conv of kernel 3, RoPE on half of each head, the causal attention with a
  sigmoid gate, RMSNorm, and a SwiGLU feed-forward net of 8/3 times the width. The blocks 4, 8 and
  12 (the encoder, then the forecaster) also have the variate attention. Each channel is a series
  of its own, thus the variate attention reads only its own channel. With `--covariates`, it reads
  the rows of the series ([The covariates](#the-covariates)).
- Heads of 64 values (5 heads at width 320), no dropout, no DropKey, no muP. h and f leave their
  stack through an RMSNorm. A token does not read the left padding of its window.
- Our latent sphere: the forecaster reads the latents h at the norm sqrt(width), and gives f at
  this norm. SIGReg reads e and h before the sphere. The patch embedding e and the query tokens
  are learned input embeddings: they do not go on the sphere.
- The head of a Timestral backbone gives the 21 quantiles of Timestral, 0.01 to 0.99, which cannot
  cross.

Each flag below turns one block of our model on again, or turns our latent sphere off. The table
gives the value of `--arch timestral`.

| Flag | Default | Effect | Example |
|---|---|---|---|
| `--query-tokens` | off | The forecaster reads the latents h, then one query token (a learned vector) for each patch. The query token of patch p forecasts the latent of p from the patches before its forecast block. In training, random blocks of 1 to `--forecast-block` patches tile each window, as in Timestral. One pooled term of each loss reads all the query tokens. Without the flag, the forecaster rolls out as ours | `python3 train.py --arch timestral --query-tokens` |
| `--forecast-block` | 12.5 % of the patches of `--window`: 8 (1,024 values), 32 (4,096 values) | With `--query-tokens`: the longest forecast block, in patches. The length of each block is uniform from 1 to this value. 12.5 % is the share of Timestral (32 of 256 patches) | `python3 train.py --arch timestral --query-tokens --forecast-block 4` |
| `--window` | 1024 | The values of a training row, in patches of `--patch` values. It sets the real rows, the synthetic rows and the window of the backbone. A shorter series gets NaN on its left: values that are not observed. The head and the score read the window of the backbone | `python3 train.py --arch timestral --query-tokens --window 4096` |
| `--patch` | 16 | The values of a patch. 32 needs `--arch timestral`: a row of 8,192 values then has 256 patches, as in Timestral (512 with 16). The save keeps it, and the head and the score read it from the save. `--window` must be a multiple of it, and the default `--forecast-block` follows the patches of the window (32 of 256 at 8,192 values). An `--init-from` save must have the same patch | `python3 train.py --arch timestral --query-tokens --window 8192 --patch 32` |
| `--covariates` | off | Each GiftEvalPretrain draw is one series: its target rows and its past covariate rows. The variate attention reads the rows of a series. See [The covariates](#the-covariates) | `python3 train.py --arch timestral --query-tokens --covariates` |
| `--norm ewma` | `timestral` | our EWMA normaliser in place of the input block | `python3 train.py --arch timestral --norm ewma` |
| `--patch-embedding gru` | `timestral` | our GRU patch encoder, with its LayerNorm. It reads the values of a patch, without flags | `python3 train.py --arch timestral --patch-embedding gru` |
| `--time-scale-embedding learned` | `zero` | the 3 + 3 numbers of the frequency and the seasonality in each patch | `python3 train.py --arch timestral --time-scale-embedding learned` |
| `--latent-sphere false` | `true` | no latent sphere, as the runs of the code e2c14843 and before | `python3 train.py --arch timestral --latent-sphere false` |
| `--qk-norm true` | `false` | our RMSNorm of Q and K on each head | `python3 train.py --arch timestral --qk-norm true` |
| `--attn-out-norm true` | `false` | our RMSNorm of the output of the attention | `python3 train.py --arch timestral --attn-out-norm true` |
| `--block-norm layer` | `rms` | our LayerNorm without bias before the attention and before the feed-forward net | `python3 train.py --arch timestral --block-norm layer` |
| `--ffn gelu` | `swiglu` | our feed-forward net: GELU, 4 times the width | `python3 train.py --arch timestral --ffn gelu` |
| `--dropout 0.1` | 0 | our dropout in the attention, in the feed-forward net and after each branch. At a head size of 24 or 32, the fused attention drops the weights after the softmax (`--kernels`) | `python3 train.py --arch timestral --dropout 0.1` |
| `--dropkey 0.7` | 0 | DropKey in the encoder | `python3 train.py --arch timestral --dropkey 0.7` |
| `--mup true` | `false` | muP: the width rules of muP and the depth rule of Depth-muP, from a base model (the 4 flags below). It excludes `--completep` ([muP and CompleteP](#mup-and-completep)) | `python3 train.py --arch timestral --mup true --heads 8` |
| `--completep true` | `false` | CompleteP: its width and depth rules with alpha = 1, from the base model of the 4 flags below. It excludes `--mup` ([muP and CompleteP](#mup-and-completep)) | `python3 train.py --arch timestral --completep true --heads 8` |
| `--mup-base-width 256` | 64 | With `--mup true` or `--completep true`: the width of the base model, with the heads of `--heads`. A weight with m times the fan-in of the base gets the rate `--lr` / m and the weight decay 0.1 × m. The attention scale is sqrt(base head size) / head size. At the base width and the base depth, the rates, the weight decays, the AdamW epsilons and the attention scale are those of no muP | `python3 train.py --arch timestral --width 512 --heads 8 --mup true --mup-base-width 256` |
| `--mup-base-layers 6` | 3 | With `--mup true` or `--completep true`: the layers of each stack of the base model. In a stack of L layers, `--mup true` multiplies each residual branch, and the rate of each weight matrix of a branch, by sqrt(base / L). `--completep true` multiplies each residual branch, and the AdamW epsilon of each parameter of a block, by base / L | `python3 train.py --arch timestral --mup true --heads 8 --mup-base-layers 6` |
| `--mup-init-input 1` | 0.3 | With `--mup true` or `--completep true`: the factor of the init of the input weights of the patch embedding. 1: the init of no muP | `python3 train.py --arch timestral --mup true --heads 8 --mup-init-input 1` |
| `--mup-init-output 1` | 0 | With `--mup true` or `--completep true`: the factor of the init of the output weights of the last layer of each stack. 0: zero at init. 1: the init of no muP | `python3 train.py --arch timestral --mup true --heads 8 --mup-init-output 1` |
| `--heads 8` | width / 64 | our 8 heads of 40 values | `python3 train.py --arch timestral --heads 8` |
| `--conv-kernel 0` | 3 | no conv | `python3 train.py --arch timestral --conv-kernel 0` |

The limits:

- `--arch timestral` reads no `--loss values`, `--norm instance` or `--patch-embedding timesfm`.
  `--query-tokens`, `--forecast-block`, `--qk-norm`, `--attn-out-norm`, `--block-norm`, `--ffn`,
  `--mup` and `--completep` need it.
- RoPE needs a head size (width / heads) that is a multiple of 4. A width that is not a multiple
  of 64 needs `--heads`. `--mup true` and `--completep true` need `--heads` that divides the base
  width / 4: 16 at the default base width 64. `--mup-base-width`, `--mup-base-layers`,
  `--mup-init-input` and `--mup-init-output` need `--mup true` or `--completep true`.
- muP with the shape of the model as its base and the 2 init factors at 1 changes nothing. Thus
  the FLAGS of run [E] (width 256, 8 heads, 6 + 6 layers) with `--mup true --mup-base-width 256
  --mup-base-layers 6 --mup-init-input 1 --mup-init-output 1` train [E] bit for bit, also with
  `--completep true` in place of `--mup true` (`tests/test_mup.py` checks this rule at the width 16, with 2 heads and
  2 + 2 layers). At width 512 (8 heads of 64), muP then changes the attention scale, the rates, the weight decays and
  the init from this base.
- With `--query-tokens`, each patch after the first real patch of a window has one query token.
  The token of patch p goes toward the teacher latent of patch p. One term of each loss replaces
  the 4 terms of the horizons, and its mean reads each query token at the weight 1. The term has 4
  times the weight of one horizon: 40 × L_align (`--loss align`, also 0.1 × L_rep), or 4 × the
  joint loss (`--loss contrastive`). SIGReg on e and on h keeps the weight 1. The losses CSV
  gives `l_align` or `l_joint`. With `--loss contrastive`, it also gives the 2 positive pairs of
  the fraction, with no gradient: `cos_forecast` and `cos_latent` are the mean cosines of the
  forecast pair and of the representation pair. `gap_forecast` + `gap_latent` is the gap of the
  numerator to its maximum (both cosines at 1), split between the 2 pairs (`loss.positive_parts`).
- With `--loss contrastive --query-tokens`, the losses CSV also gives 2 parts of the negatives of
  the fraction, with no gradient (`loss.floor_parts`). K is the count of the negatives in the
  denominator of an anchor in this batch. The denominator pools the anchors of all the rows at the
  same time and channel. Thus the padding and the mixup change K from one step to the next. P is
  the count of the positive pairs of an anchor: 2, or 1 with `--representation-pair false`. An
  anchor with no forecast, for example of a past covariate row, has P = 1: the representation pair
  only ([The covariates](#the-covariates)).
  - `l_floor` = log(1 + K e^(-1/tau) / P): the loss with each positive pair at cosine 1 and each
    negative at cosine 0.
  - `gap_negatives` = log(denominator) - log(P e^(1/tau) + K): the negatives above that floor.
  - `k_f` and `k_h`: K of the f side (the negatives of f_t, `--forecast-negatives`) and of the h
    side (the negatives of h_t: `channels`, `times`, `series`). The CSV gives the means over the
    kept anchors, thus K = `k_f` + `k_h`. With `--forecast-negatives forecasts-rows`, the f side is
    `forecasts` + `rows`.
  - `negatives_f` and `negatives_h`: `l_floor` + `gap_negatives`, split by the share of each side
    in the sum of the negatives of the denominator.

  At each step, `l_joint` = `l_floor` + `gap_forecast` + `gap_latent` + `gap_negatives`, to the
  fp32 rounding. Also, `negatives_f` + `negatives_h` = `l_floor` + `gap_negatives`. With
  `--representation-pair false`, `gap_latent` is 0. `cos_latent` stays: it is the cosine of the pair
  that the fraction does not read.
- `--window` is a multiple of `--patch` (16 or 32), with 2 patches or more. A value other than 1,024 needs
  `--arch timestral`: a save of our backbone does not hold its window.
- With `--window`, the synthetic rows keep their shape over the longer row, as in
  timestral-reproduction. The fork of a forked ARMA pair is in [window / 4, 3 window / 4]. The
  crossfade width is in [window / 128, window]. The slopes of a composite trend have the standard
  deviation 0.003 × 1,024 / window. The periods of the waves do not change.
- `--forecast-block` needs `--query-tokens`, and it is 1 to the patches of the window minus 1 (63
  at 1,024 values, 255 at 4,096). The query tokens have no horizon, thus they refuse `--horizons`
  and `--horizon-weights`.
- In training, the distance of 2 tokens is at most T - 1, with T the patches of the window (64
  at 1,024 values). RoPE saw no longer distance. Thus a pass of the B4 score reads at most the
  last T latents. With `--query-tokens` and a forecast block of K patches, it reads at most the
  last T - K latents (56 at 1,024 values, 224 at 4,096), then at most K query tokens.

The 2 runs of #513: L_align, and the joint loss with tau 0.3. `--steps 166000` gives the EMA ramp
of the reference runs at each save. `train.py` does not stop at 100k: stop each run by hand right
after its 100k save, when `<run name>_100k.pth` and `<run name>_100k_optimizer.pth` both load.

```bash
python3 train.py --arch timestral --query-tokens --steps 166000 --run-name timestral_dhf8_align
python3 train.py --arch timestral --query-tokens --steps 166000 --loss contrastive --run-name timestral_dhf8_tau03
```

The same 2 runs on rows of 4,096 values, at the same batch of 256 rows. A step holds about 19 GB
on the GPU. An RTX 5090 gives about 1.3 steps/s: 100k steps in about 21 h. A head of such a
backbone holds about 9 GB. Thus one run and one head fit together on an RTX 5090 (32 GB). An RTX
4090 (24 GB) holds one run alone.

```bash
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name timestral_w4096_align
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --loss contrastive --run-name timestral_w4096_tau03
```

### muP and CompleteP

`--mup true` and `--completep true` exclude each other: a command with the 2 flags stops at the
start. The 4 flags `--mup-*` give the base model.

`--mup true` is muP. The width rules come from Tensor Programs V, with Adam. The depth rule is that
of Depth-muP, Eq. 1 and Table 1 of Tensor Programs VI (Yang, Yu, Zhu and Hayou, ICLR 2024,
[arXiv 2310.02244](https://arxiv.org/abs/2310.02244)). The encoder and the forecaster each have
their own count of layers L. B is `--mup-base-layers`.

- Each residual branch gets the factor sqrt(B / L): the time attention, the variate attention and
  the feed-forward net of each layer. The paper writes a / sqrt(L). Here a = sqrt(B), thus a stack
  of B layers keeps the factor 1.
- With AdamW, the rate of each weight matrix of a branch gets the same factor. The width factor
  of the rate stays. The paper writes this rate η / sqrt(L). These matrices are the attention
  projections, the gate of the attention and the 2 linear layers of the feed-forward net.
- The depth does not change the init, the AdamW epsilon or the weight decay. The paper gives no
  depth rule for the biases, the norm gains and the depthwise convolution. They keep their width
  rules.

The limit: the paper proves the depth rule for blocks of depth 1 only. Each branch of a
transformer layer has 2 linear layers in sequence: a block depth of 2. Sec. 10.3 of the paper:
"no parametrization of (learning rate, block multiplier) will be able to robustly transfer
hyperparameters across depth for transformers".

`--completep true` is CompleteP with alpha = 1: Table 1 of Dey and others, 2025
([arXiv 2505.01618](https://arxiv.org/abs/2505.01618)). m_N is the width / `--mup-base-width`, and
m_L = L / B in each stack.

- Each residual branch gets the factor 1 / m_L = B / L.
- The init, the rates and the weight decays are those of the muP width rules. Table 1 gives the
  same rules, and the depth does not change them. The PyTorch init of a hidden weight has the
  variance 1 / (3 fan-in): at m_N times the base width, it is the variance of the base divided by
  m_N, as in Table 1.
- The AdamW epsilon 1e-8 gets the factor of the table below. Table 1 gives the first 2 rows. The
  other rows are our choices.
- Our backbone has no unembedding: h and f go from an RMSNorm into the loss. Thus the output
  multiplier 1 / m_N of Table 1 has no weight.
- The attention logit scale is sqrt(base head size) / head size, as with `--mup true`. The paper
  writes Q^T K / N, with a fixed head size of 64. Our head size changes with the width.
- Table 1 gives no weight decay rule for the embeddings, the norms and the biases. They keep 0.1.

| Parameters | AdamW epsilon |
|---|---|
| Each parameter of a residual block: the weight matrices, the norms, the depthwise convolution | 1e-8 / (m_N × m_L). A weight matrix uses its fan-in factor m for m_N: m = 1,365 / 683 for w3 of SwiGLU at 2 times the base width |
| The embeddings: the input weights of the patch embedding and their biases, the query token, the label tables | 1e-8 / m_N |
| The hidden layer of the patch embedding and its bias | 1e-8 / m |
| The 2 norms after the stacks | 1e-8 |

Our backbone (`--arch ours`) keeps the muP of the paper runs. It has the width rules, and each
residual branch times B / L: the residual scale of CompleteP (alpha = 1). No flag gives this rule
to the Timestral backbone.

A save of muP holds the 4 arguments of muP and its rule (the buffer `mup_config`).
`model.load_backbone` (`train_head.py`, `score.py`) then gives each layer the muP scales of its
training, and a `--resume` with other muP flags stops. A save of the code before this buffer loads
and resumes as before, but not with `--completep true`: that code had no CompleteP. A record with
no rule comes from the code before the 2 flags. That code is `--completep true` with the AdamW
epsilon 1e-8 for each parameter. When each stack has B layers, its model is that of `--mup true`:
it loads and resumes as `--mup true`. At another depth, no flag gives its model, thus the load and
the `--resume` stop with an error. The run [L9] (9 + 9 layers, B = 6) is this case: the epsilon of
its blocks is 1e-8, and 1e-8 / 1.5 with `--completep true`.

This example is [L9-Fixed]: the flags of [L9] with Depth-muP. The width 256 is the base width,
thus muP changes only the depth. Each branch and the rate of each weight matrix of a branch get the
factor sqrt(6 / 9) = 0.816. In [L9], each branch had the factor 6 / 9.

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule ramp \
  --window 32768 --batch-size 64 --covariates --arma-ratio 0.03125 --composite-ratio 0.0625 \
  --crossfade-ratio 0.078125 --mixup-p 0.3 --seed 1 --steps 130000 --lr 1e-3 --warmup 10000 --schedule linear \
  --width 256 --heads 8 --patch 16 --forecast-block 64 --late-queries off --latent-sphere true \
  --encoder-layers 9 --forecaster-layers 9 --mup true --mup-base-width 256 --mup-base-layers 6 \
  --mup-init-input 1 --mup-init-output 1 \
  --run-name timestral_w32768_d256h8_l9_align_cov_rep1c_sphere_mupe_depthmup_p16_scratch_emaramp_b64_fb64_d2z130k
```

### The values that are not observed

A run of `--arch timestral` follows the rules of Timestral for the values that are not observed
(#518):

- NaN marks each value that is not observed: the left padding of a window and each missing value
  of a series. The left padding is the values before the start of a short series.
  timestral-reproduction fills a missing value with the value before it, but no statistic, flag or
  loss reads this value. Thus here it stays NaN (`data.cut_window`).
- A finite 0 is a value, also at the start of a series. Only the left padding of a window is
  padding. The forecast blocks start after the first patch with an observed value.
- The input block reads the observed values only. The statistics skip a missing value, the value
  gets 0, and its flag is 1. With `--norm ewma`, the EWMA reads the observed values only, in their
  order.
- A mixup value is NaN when it is NaN in one of the 2 rows. A crossfade value is NaN when it is
  NaN in one of the 2 rows. The crossfade z-scores each of the 2 rows over its observed values.
- A patch with no observed value is padding for L_align, L_rep and SIGReg. A patch of missing values
  after the start of the series is a key of the attention, as in Timestral.
- The loss of the head reads the observed values only. A target also needs an observed value of
  its row in its frame.
- A context of the score has the layout of a training row. It has NaN on the left of a short
  series and in place of each missing value.
- With `--covariates`, a query token of a row that starts after its series stays active, as in
  Timestral ([The covariates](#the-covariates)).

The save holds the rules: `"missing": "timestral"` in its `arch_config`. A save before #518 has no
such key, and it keeps the rules of that code. These rules put zeros on the left of a short series,
and each 0 before the first nonzero value of a series is padding. The value before a missing value
fills it. A query token that reads no valid key of its row before its block is not active. The
head and the score of such a save read the rows and the contexts of that code (`data.legacy_rows`),
with the numbers of that code. A `--resume` of such a save keeps its rules. An `--init-from` of
such a save starts a new run with the rules of Timestral. Our backbone (`--arch ours`) keeps the
rules before #518.

### The covariates

`--covariates` trains with the covariates of GiftEvalPretrain, as the released Timestral does
(#513). The default is off: each window is a series of its own. A draw of the stream cuts some
variates of one row of the corpus at one start: variates of the target, and variates of
`past_feat_dynamic_real`, the past covariates. The cap of uni2ts sets the count of these variates,
with and without the flag. With the flag:

- The rows of a draw are one series, with one series id. The rows of the target are targets. The
  rows of `past_feat_dynamic_real` are past covariates. GiftEvalPretrain has no known-future
  covariate.
- The shuffle buffer holds 4,096 draws, not 4,096 windows. A step holds exactly its
  GiftEvalPretrain rows: whole draws, then padding rows. A draw that does not fit in the free rows
  of a step waits for the next step. When 64 draws wait, padding rows fill the step. A padding row
  has no observed value (NaN only), thus no loss reads it. It is a target and a series of its own.
- The synthetic rows and the crossfade rows are targets, each a series of its own. A crossfade row
  and the mixup can blend a past covariate row: they mix the values only.
- The variate attention reads the rows of the series, with the mask of the released code
  (`variate_firewall` with the target rows): a past covariate row reads no target row. This
  applies in the student, in the teacher and in the query stream. The rows of a series share their
  forecast blocks. If not, a target reads covariate values from inside its block. The blocks start
  after the first real patch of the series. A row with no observed value does not move this start,
  as in the released code (`group_first_observed_patch`).
- Each query token of a block is active, as in the released code. A row that starts after its
  series has query tokens that read no valid key of their row before their block. The variate
  attention reads these tokens. The loss reads their forecasts after the first observed patch of
  the row. Such a token stays 0 until it reads other rows in a variate attention (`forecast_query`
  is 0 at init). The RMSNorm of 0 multiplies its gradient by 1,000 at each layer. The rules before
  #518 do not make such a token active. In a run with no such rule, the AdamW state of
  `forecast_query` became inf (#513, round 4).
- A past covariate row is no anchor of L_align: the score reads no forecast of a covariate. It
  stays in L_rep and in SIGReg on e and on h, and its teacher keys stay negatives of the other
  rows. The other rows of its series are in the `series` family. The `channels` family is empty.
- In the contrastive loss, a past covariate row is an anchor h_t, but no anchor f_t
  (`loss.anchor_masks`). Thus it has no forecast pair and no negatives of the f side. With the
  representation pair, the mean reads its fraction with this pair only (P = 1). With
  `--representation-pair false`, it has no fraction. In the 2 modes, the negatives of its h_t stay
  in the pooled negatives of its time, thus the loss pushes its h_t from these keys.

The first line after the parameters gives the target rows, the past covariate rows and the
padding rows of the GiftEvalPretrain rows of the first batch. On the full index, 24.4 % of the
GiftEvalPretrain rows are past covariates (a draw of the index with no read: 24.8 %).

This example adds the covariates and the constant positive of L_rep to the run of 4,096 values:

```bash
python3 train.py --arch timestral --query-tokens --window 4096 --steps 166000 --run-name <name> \
  --covariates --rep-weight 1 --rep-positive constant
```

The limits:

- The flag needs `--arch timestral --query-tokens` and `--channels 1`.
- The flag needs real rows. A run on synthetic rows only refuses it ([The data mix](#the-data-mix)).
- The GiftEvalPretrain rows of a step must hold the largest draw of the index, 53 rows (CMIP6). If
  not, the stream stops with an error.
- About 24 % of the GiftEvalPretrain rows have no L_align term and no forecast pair. Thus a step
  has fewer anchors of L_align and fewer anchors f_t than with no flag. With the representation
  pair, the mean of `l_joint` also reads the past covariate rows, about 50 of the 256 rows of a
  step. Thus `l_joint` is not comparable with a run with no flag.
- The variate attention of a step reads a mask of [2T, B, B] values. At 72 rows of 4,096 values,
  300 steps on a shared RTX 4090 gave 6.5 steps/s and a peak of 4,882 MiB with the flag, against
  6.0 steps/s and 4,478 MiB with no flag.
- With no flag, the batches and the losses are those of before, bit for bit.

### Saves and resume

A run writes `<run>_losses.csv`, `<run>_<k>k.pth` every `--save-every` steps and at `--save-at`
(250, 1,000 and 166,000 by default), and `<run>_final.pth`. Each save has its `_optimizer.pth`: the
optimizer, the step, `--schedule`, `--steps`, `--lr` and `--warmup`, the file of `--init-from`, the
stream position, and the generators of the CPU and of the GPU. A stop on a NaN loss writes
`<run>_EMERGENCY_<step>.pth`.

`--steps` is the length of the full run: the cosine, the linear decay and the EMA ramp follow it. A run in
parts keeps the same flags and adds `--resume <run>_<k>k.pth`. The resumed run writes `<run>_r2_*`, and its stream
reads new windows from its position. A run with 0 real rows has no stream. With `--mix timestral`, the
count of its synthetic rows gives the position, thus a resumed run makes new synthetic rows. The
synthetic seed of `--mix paper` has no position: a resumed run of this mix makes the same synthetic rows again.

The generator of the GPU gives the sign flips, the mixup partners, the projections of SIGReg, the masks of DropKey
and dropout, and the seeds of the dropout of the fused attention. Each save keeps the state of this generator, and a `--resume` continues from this state. A save of the code
before `--reseed-gpu` does not have this state. Its resume starts the generator again from `--seed`, as each resume of
that code did. The log of each resume on a GPU has one of these lines: `the GPU generator continues from the save`, or
`the GPU generator starts again from --seed`.

`--reseed-gpu` keeps the behavior of that code: the generator starts again from `--seed` at each start. A new run also
accepts the flag, thus each start of a run can have the same flags:

```bash
python3 train.py --arch timestral --query-tokens --run-name <run> --resume checkpoints/<run>_50k.pth --reseed-gpu
```

When the save or the command has `--schedule linear`, the command must give the `--schedule`, `--steps`, `--lr`
and `--warmup` of the save. If not, the run stops with an error before its first step. A save of the code before
`linear` has no record of these 4 flags. It resumes with `constant` or `cosine`, as before. With `linear`, it
stops with an error, because its rates were not those of the decay.

### A second stage from a save

`--init-from <save>` starts a new run at step 0 from the weights of a save `<run>_<k>k.pth`. It loads all the
weights of the model, also those of the EMA teacher. The other parts are new: the AdamW, the rates, the stream of
`--seed` and the row counts. The run does not read the `_optimizer.pth` of the save. Each save of the new run
records the file of `--init-from` (`init_from` in its `_optimizer.pth`).

- The command must give the model flags of the save, for example `--width` and `--heads`. If not, the run stops
  with an error before its first step, and the error gives the different flags. A save of our backbone does not show
  `--dropout` and `--dropkey`, thus the run does not check these 2 flags.
- Only `--window` and `--forecast-block` can change: no weight changes with them. The run takes all the weights of the
  save, and the window and the forecast blocks of its command. Thus its saves, its heads and its scores read the
  window of the command. Example: a second stage at window 32,768 from a save of window 8,192.
- To continue the new run, keep all its flags and add `--resume <run>_<k>k.pth`, as the run scripts do. The run then
  reads the weights of this save only, not the file of `--init-from`. When the save records another `--init-from`, or
  none, the run stops with an error that gives the 2 values. A `--resume` with no `--init-from` also continues the run.

This example is the second stage of arm 3 of timestral-reproduction#25 with our model and our batch. It starts from
the save of step 80,000 of the L_align run on synthetic rows only ([The data mix](#the-data-mix)). Then it trains
L_align for 80,000 steps on real and synthetic rows, with the covariates and the linear decay of the rate:

```bash
python3 train.py --arch timestral --query-tokens --rep-weight 1 --rep-positive constant --ema-schedule constant \
  --window 8192 --covariates --arma-ratio 0.0303 --composite-ratio 0.0758 --crossfade-ratio 0.0909 --mixup-p 0.3 \
  --seed 1 --steps 80000 --lr 1e-3 --warmup 10000 --schedule linear \
  --init-from timestral_w8192_align_rep1c_synth_r5_80k.pth --run-name timestral_w8192_align_rep1c_cov_d2z80k
```

The 3 ratios are the shares of arm 3. They give these rows in a step:

| Rows | Arm 3, batch 66 | This run, batch 256 |
|---|---|---|
| GiftEvalPretrain | 53 (80.3 %) | 206 (80.5 %) |
| forked ARMA | 2 (3.0 %) | 8 (3.1 %) |
| composite | 5 (7.6 %) | 19 (7.4 %) |
| crossfade | 6 (9.1 %) | 23 (9.0 %) |

On average, 156 of the 206 GiftEvalPretrain rows are target rows, and 50 are past covariate rows. This average comes
from 3,000 steps of draws of the full index, with no read of the values. The largest draw of the index has 53 rows,
thus it fits in a step.

### Speed

On a GPU, a step of the Timestral backbone runs fused kernels and compiled layers (#513). The math,
the weights, the data order and the saves do not change. A save of the old code resumes in the new
code, and the reverse. The loss parts and the gradients agree with the old code to the bf16 rounding:
the new step is as near to a float32 step as the old step is
(`reports/2026-12-01_timestral_backbone/results/speed/` and `results/speed2/`). A step waits for the GPU one time, after
the backward. The batch goes to the GPU from pinned memory. The last forecaster layer of a training step,
a head step and a B4 pass computes the outputs of the query tokens only: no loss, no head and no score reads its
context outputs.

| Flag | Default | Effect | Limits | Example |
|---|---|---|---|---|
| `--kernels` (`train.py`) | `fused` | The series negatives, the sums of SIGReg and the time attention run the Triton kernels of `kernels.py`, with no Gram matrix of [B, B, T, T] values in memory. The series negatives read the real patches only. Their products are float16: on the latents of a step of 256 rows of 8,192 values (tau 1 and 2.5), the gradient of this term moves by at most 1.0e-4 of its norm. With latents near each other (a cosine of 0.99), the gradient of L_rep moves by about 2.5e-3 of its norm (`tests/test_kernels.py`). SIGReg computes one cosine and one sine for each value, and the 17 knots follow from them. The attention reads the kept keys of its mask only. The other values agree to the rounding. With `--dropout` p, the attention keeps each weight after the softmax with the probability 1 - p (rounded to 1/65,536), and divides it by this probability. The sums of the softmax add all the weights, as `dropout_p` of `scaled_dot_product_attention`. A Philox random number of the seed and of the place of a weight gives its mask, thus the backward draws the mask of the forward again. Each pass draws its seed from the GPU generator, thus a resume continues with the same draws. `torch`: the code of `loss.py`, and `scaled_dot_product_attention` | A GPU and Triton. On the CPU, the torch code runs. The attention of torch also runs with a head size other than 16, 24, 32, 64 or 128, with `--dropout` at a head size other than 24 or 32, and in the encoder of the student with `--dropkey`. At a head size of 24 or 32 (8 heads at width 192 or 256), one program of the attention reads the keys for a group of heads (`kernels.HEADS_FWD`). The head size 64 (8 heads at width 512) runs its own kernels, with one head in each program (`kernels.HEAD64_FWD`). The frozen backbone of `train_head.py` and of `score.py` runs the fused attention with no flag: in eval mode, it has no dropout and no DropKey | `python3 train.py --arch timestral --query-tokens --kernels torch` |
| `--compile` (`train.py`) | `true` with `--arch timestral`, else `false` | `torch.compile` of each layer of the Timestral backbone: the small kernels of a layer fuse into few kernels. The forecaster then has no gradient checkpoint: a compiled layer keeps one half of the values that it keeps by default for its backward, and computes the others again (`MEMORY_BUDGET` of `model.py`). With `--dropout`, a compiled layer keeps all these values (`DROPOUT_MEMORY_BUDGET`): with a smaller budget, torch 2.9 draws the dropout masks again in the backward, and the gradient then does not agree with the forward. The first step compiles for about 1 minute | `--arch timestral` on a GPU. A compiled layer draws other dropout masks than an eager layer. The compile needs a C compiler and `networkx`, which come with a pip or conda torch. A training also needs the setting `activation_memory_budget` of torch: without it, the run stops with an error that names the version of torch | `python3 train.py --arch timestral --query-tokens --compile false` |
| `--compile` (`train_head.py`) | `true` | `torch.compile` of the resblock or linear head, with dynamic shapes (the count of its latents changes at each step), and of the layers of a frozen Timestral backbone. The numbers change less than the TF32 rounding of the head | A GPU. The attention head of the paper stays eager. The first steps compile for about 1 minute | `python3 train_head.py --backbone X.pth --compile false` |

A step of 256 rows has a peak of about 11,700 MiB of allocated memory at 4,096 values, and about
23,700 MiB at 8,192 values (an RTX 5090, `results/speed2/`). `score.py` has no compile: its float32 pass spends its time in the float32
products and in GluonTS, and a compiled pass gave 1.14 times the speed of a batch, less than its
compile time on most configurations.

`--forecast-negatives matched` runs the series family 2 times. With the code of `656ccc9d`, at 256 rows
of 4,096 values (the command of `timestral_w4096_tau25_cw20`), a step on an RTX 4090 takes 0.587 s in place of 0.471 s
(+25 %). The peak GPU memory grows by 178 MiB
(`reports/2026-12-01_timestral_backbone/results/matched_negatives/checks.txt`).

## Heads and scores

A head decodes the latents of a frozen backbone into 9 quantiles of the next 16 values. The paper
heads train for 30,000 steps at batch 256 on the real rows of GiftEvalPretrain. Since #513, the
default head is the head without attention of #486: it reads one forecast latent.

| Head | Command |
|---|---|
| The head without attention (Appendix B, #486) | `python3 train_head.py --backbone X.pth` |
| The attention head of the paper | `python3 train_head.py --backbone X.pth --head attention` |
| The linear head (PR #487) | `python3 train_head.py --backbone X.pth --head linear` |

The head goes to `checkpoints/<backbone name>_<head>_final.pth`. A step of the head reads rows of
the window of the backbone: 1,024 values, or the `--window` of a Timestral backbone. The resblock head and the linear
head decode only the latents with a target value that the loss reads. The other latents add 0 to the loss and to its
gradient. With `--covariates` at 8,192 values, the loss reads about 58 % of the latents of a step. On a GPU, the run
sets `expandable_segments` in the memory cache of torch: the count of the latents changes at each step, and with fixed
segments the cache grew from 18 to 30 GB in 2,000 steps. On an RTX 5090, a resblock head step with `--covariates` at
256 rows of 8,192 values takes 153 ms in place of 227 ms (6.5 steps a second), with 10.7 GB in place of 14.7 GB of
allocated memory (`reports/2026-12-01_timestral_backbone/results/head_speed/`).

| Flag | Default | Effect | Limits | Example |
|---|---|---|---|---|
| `--schedule` (`train_head.py`) | the schedule of the head: `cosine` (resblock), `constant` (attention, linear) | One of `cosine`, `linear` and `constant`: the rate after the warmup of the head (1,000 steps for the resblock head, none for the others). `cosine`: a cosine from the rate of the head down to 0.1 of it at step `--steps`. `linear` (D2Z, [The linear decay of the rate](#the-linear-decay-of-the-rate)): a straight line from the rate of the head down to 0 at step `--steps`. `constant`: the rate of the head. With no flag, each head keeps the rate of each step of the code before the flag. The log header line and the `_optimizer.pth` of each save give the schedule and `--steps` | `linear` needs `--steps` more than the warmup of the head. A `--resume` with another `--schedule` or `--steps` than its save stops with an error. A save of the code before the flag has no record of the 2 flags, and it resumes as before | `python3 train_head.py --backbone X.pth --steps 15000 --schedule linear` |

The head of a Timestral backbone gives the 21 quantiles of Timestral. With the input block of
Timestral, the target of the latent of patch t is in the frame of the statistics at the end of
patch t, with the asinh. The score inverts the frame at the end of the context. With
`--query-tokens`, a step of the head reads one pass of random forecast blocks, as the backbone
trained. The head decodes each query token into the values of its patch, each token at the weight
1. The target of a block is in the frame of the statistics at the end of the patch before the
block: the end of the context of a pass of the score. A backbone with `--query-tokens` refuses
`--head attention`: the attention head reads the forecasts of our forecaster.

A backbone of `train.py --covariates` trains its head with `--covariates`: the stream of whole
draws, the rows of a step in one pass of the backbone with its masks, and the pinball loss of the
target rows only. Example: `python3 train_head.py --backbone X.pth --covariates`.

The scores need the GIFT-Eval data and library:

```bash
huggingface-cli download Salesforce/GiftEval --repo-type=dataset --local-dir <folder>
export GIFT_EVAL=<folder>               # or score.py --data <folder>
git clone https://github.com/SalesforceAIResearch/gift-eval && pip install --uploaded-prior-to=P7D -e gift-eval
```

| Model | Command |
|---|---|
| Our models (strategy B4) | `python3 score.py --backbone X.pth --head <head>_final.pth` |
| A backbone of `--window 4096`, with the context of dark green (1,024 values) | `python3 score.py --backbone X.pth --head <head>_final.pth --context 1024` |
| The Moirai-style model (A2V, its own value heads) | `python3 score.py --backbone M.pth` |
| The multivariate protocol, with the univariate rows of the configurations with one variate and no covariate | `python3 score.py --backbone X.pth --head <head>_final.pth --mode multivariate --out <folder> --copy-from gift_eval_results/all_results.csv` |

B4 reads the last values of each window, as many as the window of the backbone: 1,024, or the
`--window` of a Timestral backbone. `--context N` (default: that window) cuts the context to the
last N values. N is a multiple of the patch of the backbone (16 or 32), up to its window, and
`--context` needs `--head`.

`--decode timestral` (the default) decodes as the forecaster of Timestral does. The forecast is the
mean of the forecasts of the context and of its negative (the levels of the second go the other
way). Each forecast stays in [min - 10^4 s, max + 10^4 s] of the observed values of its context,
with s the scale of the normaliser at the last value. A context with no negative value gets 0 as
the floor of its forecast. Each pass of the forecaster reads the full context: the last `window`
latents, plus the query tokens of the block. `--decode ours` gives the decode before #518: no
negative pass, no cap, no floor, and passes of `window` - `block_size` latents. The scores of a
folder keep their decode: a `--resume` with another decode stops.

`score.py` writes `gift_eval_results/all_results.csv` (one row for each of the 97 configurations)
and `summary.txt`. `summary.txt` gives GM-MASE and GM-CRPS, each divided by the seasonal naive of
`paper/data/gift_eval/seasonal_naive.csv`. It gives them for the 97 configurations, then for the 55
short, the 21 medium and the 21 long terms. After a stop, `--resume` keeps the rows of
`all_results.csv` and scores the other configurations. The folder keeps the context of its scores in
`context.txt`, and `--resume` stops on a folder of another context: give each context its own `--out`.

With a Timestral backbone, B4 reads at most the last T latents, with T the patches of its window
(64 at 1,024 values). With `--query-tokens`, a pass puts min(K, the latents left) query tokens after
at most the last T - K latents. K is the `--forecast-block` of the training: by default 8 at 1,024
values and 32 at 4,096. The query latents go back in as latents for the next pass, at the mean norm
of h, as the rolled latents of our model. The CRPS reads the 9 levels of the paper, 0.1 to 0.9, which are 9
of the 21 levels: thus GM-CRPS compares with the scores of our model. MSIS reads the levels 0.025
and 0.975, thus it changes with the levels of the head.

`--mode` sets the protocol. `univariate` (the default, the protocol of all our references): each
variate of a multivariate dataset is a series of its own, with no covariate. `multivariate` (the
protocol of the published scores of Timestral): the variates of a series stay together, and
`past_feat_dynamic_real` gives past covariates, as in a training with `--covariates`. The rows of a
series read each other in the variate attention, and a past covariate row reads no target row. In
the rollout, a past covariate row is blank after the context, as in the released code: its latents
after the context are no keys. The mode needs `--head` and a Timestral backbone with
`--query-tokens`. A configuration with one variate and no covariate gives the same score in the 2
protocols. `--copy-from` copies its row from the `all_results.csv` of a univariate score. Without
it, the multivariate mode scores it with the univariate code. `context.txt` holds the mode, thus
`--resume` stops on a folder of the other mode.

## Tests

```bash
python3 -m pytest tests
```

The command runs the 719 tests, the GPU tests included. On elisa on 2027-01-02, 10 runs of c9a4f980a on each GPU ran in
turns with the 710 tests of 43d349215 (experiments): nice 0, warm caches of Triton and torch.compile, one run at a time
in the timing lock. The table gives the medians and the ranges of the wall time, and the medians of the CPU time (user
and sys) on 32 cores:

| GPU | c9a4f980a (716 tests) | 43d349215 (710 tests) | Load of the host |
|---|---|---|---|
| 1 | 11.7 s (10.2 to 12.4 s), 63.3 s of CPU time | 13.5 s (12.1 to 16.1 s), 70.4 s of CPU time | 15 to 22 |
| 0 | 13.9 s (10.1 to 15.1 s), 73.9 s of CPU time | 17.2 s (13.2 to 19.8 s), 85.0 s of CPU time | 20 to 43 |

Later, the recipe `align_code` of `tests/test_numbers.py` got back its steps 2 and 3, which add 1.0 s of CPU time. In 10
pairs in turns on GPU 1, 5c4b19be2 took 0.8 s more than 543155b2d (median), and 8 pairs of 10 were slower. In a run of
11.8 s, the CPU worker that ran `align_code` ended last, 1.7 s after the last GPU worker.

The time changes with the jobs of other users on the GPU and on the host. Before #534 the suite took 4,561 s and 776 s
of CPU time at nice 19, in 4 parts: 658 tests passed, and `test_speed` failed its bound of 1 step/s under the load of
the host (0.52 steps/s). The first run on a machine compiles the kernels of Triton and the graphs of torch.compile: it
takes more than 15 minutes at nice 19 on elisa.

A run takes more than 5 s. In a run of 12.6 s at a load of 34, the main process forks the workers 2.9 s after the
start: it imports torch, `torch._dynamo`, the code of the training and `score.py`. The first GPU worker ends last, 8.8 s
after the fork: it runs the large GPU groups and waits 2.8 s for the GPU. The GPU worker of the compiled head of
`test_speed.py` ends 8.6 s after the fork: this test alone takes 7.0 s (6.3 s of CPU time). In turns, `test_speed.py`
alone took 11.9 s, and the full suite 1.0 s more (5 pairs): the compiled tests set the time of a run. The CPU time of 63
to 74 s makes 5.8 to 6.7 s for each of the 11 workers.

The compiled head compiles again in each run. Its graph has a constant CUDA tensor (the gaps of `monotone_quantiles` in
`timestral_blocks.py`), and the cache of AOTAutograd can not store such a graph.

`tests/conftest.py` runs the tests in parallel (#534):

- The main process imports torch, `torch._dynamo`, the code of the training and `score.py` one time: 7 test files
  import `score.py`, and its import takes 0.5 s of CPU time in each process. Then it forks 6 CPU workers and the GPU
  workers, at most 1 worker for each core (`CF_TEST_WORKERS`). Each worker runs 1 thread of torch. Each
  worker collects the test files that it runs, with their own imports. As in pytest, a file or a folder that `--ignore`
  or `--ignore-glob` gives does not run.
- A worker asks for the next file or group. A file can split into groups (`@pytest.mark.group`): the groups of one file
  run in parallel workers. The GPU tests of a file make groups of their own. The files that take the most time start
  first (`FIRST` in `tests/conftest.py`). When a worker collects a file, it runs one group, and the other groups go to
  the front of the queue, before the files that wait: the groups of the file that a worker collected last come first. A
  GPU worker takes the first GPU group of the queue. It takes a CPU group only when no GPU group can come for it: while
  the queue has a GPU file or a GPU group for it, or another worker collects a GPU file, it waits. A worker with no task
  waits while another worker collects a file, and while the queue has a file that a live worker can take: the file can
  give it groups, for example the CPU tests of a GPU file. A worker asks for its next task when it starts the last test
  of its group, thus a test must not wait for a test of another worker: the 2 workers can wait for each other. A long
  last test also keeps the next group of its worker: the long groups of `test_speed.py` and `test_numbers.py` end with
  a short test.
- The GPU tests (`@pytest.mark.gpu`) run in the GPU workers, on the GPU with the most free memory. Before the fork,
  the main process reads the PCI bus id and the free memory of each GPU with `nvidia-smi`, thus with no start of CUDA.
  It sorts the GPUs by the bus id: the order of `CUDA_DEVICE_ORDER=PCI_BUS_ID`. With 3,500 MiB free or more on the GPU
  of the tests, it forks 5 GPU workers, else 3 (`CF_TEST_GPU_WORKERS` sets the count). When
  `CUDA_VISIBLE_DEVICES` gives a UUID, or the order of the GPUs is not the order of the bus, it reads the least free
  memory of all the GPUs. The header of the output gives
  the counts, for example `runner: 11 workers, 5 GPU workers (the GPU has 13023 MiB free or more, 5 GPU workers need 3500
  MiB)`. With no `nvidia-smi` or an error of `nvidia-smi`, the header says `the free memory of the GPU is unknown`, and
  the runner forks 3 GPU workers. `CUDA_VISIBLE_DEVICES` has priority over the choice of the GPU: when you set it, the GPU
  workers use its first GPU (an empty value: no GPU). The allocator of torch has a limit of 800 MiB in the first GPU
  worker and of 250 MiB in each other one (`CF_TEST_GPU_MIB=800,250`, empty for no limit, a limit below 1 MiB stops the
  run). A test above its limit fails. Only the first GPU worker runs the large GPU groups (`large=True`, more than 200
  MiB), for example `test_speed` (648 MiB). CUDA takes 450 to 480 MiB more in each worker: 5 GPU workers took up to
  3,436 MiB (14 runs on 2027-01-02, `nvidia-smi` every 0.25 s), the first one 1,288 MiB, and 3 GPU workers up to 2,416
  MiB. Check the room of the GPU, or book it (3,500 MiB), before a run on a shared GPU. On elisa, a run with no
  booking must stay below 2,000 MiB and 15 minutes (rule 7 of the concept
  `gpu-booking` of Tonk): give it 2 GPU workers, `CF_TEST_GPU_WORKERS=2 python3 -m pytest tests`. It took 1,712 and
  1,756 MiB at its peak and 29.5 s (1f0740b7b). The other workers see no GPU. With no GPU, the GPU tests skip.
- A GPU sync waits 8 to 14 ms on a GPU with the jobs of other users (elisa, 2027-01-02), and the GPU workers wait
  together. In turns in the timing lock (7 pairs on each GPU, 2027-01-02), 6 CPU workers and 5 GPU workers took 11.7 s
  on GPU 1 and 13.6 s on GPU 0 (medians), and 6 CPU workers and 3 GPU workers 15.4 and 16.4 s, with 7 and 9 s less CPU
  time. The compiled tests of `test_speed.py` make 3 groups (the compiled step, the compiled head, the dropout path).
  With 5 GPU workers, each of these groups has a GPU worker of its own, and each of these workers starts the compiler
  of torch one time (about 2 s).
- The tests keep the caches of torch.compile and Triton in `~/.cache/contrastive-forecasting-tests`
  (`TORCHINDUCTOR_CACHE_DIR`, and `TRITON_CACHE_DIR` in its folder `triton`), when you set no folder. Without this
  setting, the kernels of `kernels.py` compile into `~/.triton/cache` until torch.compile compiles a graph that is not in
  its cache. Then torch.compile moves the cache of Triton to `/tmp` for the rest of the process, and the kernels of the
  later tests compile again.
- The CPU workers collect no garbage (`gc.disable`): the tests make many objects, and each worker ends after its last
  test. The GPU workers collect garbage: a cycle of objects can hold GPU memory.
- A GPU worker waits for the GPU with a blocking sync (`CU_CTX_SCHED_BLOCKING_SYNC`), not with a spin of a CPU core.
  The GPUs of elisa run the jobs of other users, and the spin took about 15 s of CPU time in each run (#534).
- glibc malloc keeps the memory that a process frees, and gives no memory with mmap: a new tensor takes the pages of a
  freed tensor with no page fault. The CPU tests take about 6 s less CPU time (the system time of the page faults), and
  all the processes together take up to 2,550 MiB of host memory, against 1,862 MiB without this setting (the CPU tests
  of 49e5aee1c, PSS sampled every 0.25 s). With no glibc, no change.
- torch.compile compiles in the process of its test (`TORCHINDUCTOR_COMPILE_THREADS=1`), with no pool of compile
  processes. `TORCHINDUCTOR_VEC_ISA_OK=1` skips the check of each vector instruction set of the CPU (a Python process
  that imports torch): on elisa the compiler finds AVX2 with and without the check.
- Before each test, a fixture sets 1 thread, the seed 0 and the default TF32 flags: a test does not read the state of
  the tests before it in its worker.
- A test that fails in a worker, a worker that stops (with an error, or in a test or in the collection of a file), a
  collected test with no result, and a file or a group that no worker runs each fail the suite. At the limit of `-x` or
  `--maxfail`, the main process stops all the workers at once (SIGTERM, then SIGKILL after 5 s, `CF_TEST_STOP_SECONDS`),
  and a worker stops at the limit of its own failures. A collection error stops the run, as in pytest, unless you give
  `--continue-on-collection-errors`. A wrong count of workers and a GPU memory limit below 1 MiB stop the run with a
  usage error: `CF_TEST_WORKERS` must be 1 or more, and `CF_TEST_GPU_WORKERS` from 1 to `CF_TEST_WORKERS`
  (`tests/test_runner.py`).
- The workers collect the Python test files and the doctest text files of a folder (`--doctest-glob`, `test*.txt` by
  default). They find these files by the file name, not by a pattern with a folder in `python_files`, and they do not
  follow a symlink to a folder. For such a collection, use `CF_TEST_WORKERS=1`: then pytest collects the files itself.
  `--doctest-modules` collects the doctests of each Python file: then all the tests run in the main process, as with
  `CF_TEST_WORKERS=1`.
- `python3 -m pytest tests --lf` runs the tests that failed in the last run. When the cache holds no failed test, it
  runs all the tests, as pytest does by default (`--lfnf all`). The main process keeps the failed tests of each run in
  the cache of pytest (`.pytest_cache`). After an error in the collection of a file or of a class, the cache holds the
  file or the class. In a run with workers, its tests replace this entry only after a successful collection report of
  this file or class. A run of one test of the file (`file.py::test`) does not change the entry, as in pytest. With
  `--lf`, and with `--ff`, `--nf` and `--sw`, the tests run in the main process, as with `CF_TEST_WORKERS=1`: a worker
  collects its own files only, and there `--lf` also ran each test of a file with no failure.
- `CF_TEST_WORKERS=1` runs all the tests in the main process, in the order of pytest, with the collection of garbage and
  with no limit of GPU memory: use it with a debugger.

`tests/test_numbers.py` trains 3 steps of a small model for each loss, then 3 steps of each head, on the CPU, with the
recipes and the heads of before #534 and 1 recipe with DropKey. Our backbone has the width 32, and the Timestral
backbone has the width 64 and a window of 256 values. The GRU of our patch encoder has 13 units, and SIGReg draws 29
projections, in place of the 128 and 1,024 of the code: these 2 sizes take most of the time of a step, and no code path
reads them. `tests/sizes.py` sets the 2 sizes in a block (`sizes(units, projections)`). Its fixture `small_sizes` gives
23 units and 37 projections to each test of the 11 other test files that train and import it. In each of these tests,
23, 46, 69 and 37 are no other dimension of a tensor. A limit just above a small size fails the recipe `align_code`
below or `tests/test_sigreg_time.py`, which keep the sizes of the code.
The recipe `align_code` has the sizes of the code: its 3 stored rows are the 3 rows of the recipe align of bd8da64e2, bit
for bit. The test compares each value, within a relative 5e-5, with the stored numbers of `tests/data/numbers.json`, which
come from the code of 87d62f02. In the same run, that code gives the stored numbers of bd8da64e2, at the settings of
bd8da64e2, bit for bit. Then `score.py` scores each head with B4 on the corpus of the tests: `all_results.csv` must
agree with the stored rows of the same code. The Timestral backbone with `--query-tokens` has stored numbers for each
loss, the 2 recipes of run C, the resblock head and B4. The seeds of the recipes `additions` and
`timestral_contrastive` give a mixup at the steps 2 and 3: a fault that drops the mixup of step 3, or of the step after
a mixup, fails them. The recipes run in 6 groups, with their heads: the group of
values starts first, and its last test is short.
`tests/test_negatives.py` checks a subset of `--negatives`. `tests/test_fraction.py` checks the
contrastive fraction without the representation pair, with `--forecast-negatives matched` and with
the anchors that have no forecast, and the parts of the negatives in the losses CSV, against a loop
over the anchors. It also checks the count of each side against the count with all vectors at 0,
and against a direct count.
`tests/test_timestral.py` trains a small Timestral backbone, its head and its B4 forecast with each
flag of the Timestral backbone. It also checks that the pooled loss is the mean over the query
tokens, that a query token reads only the patches before its block, that a pass of the score gives
the query tokens of the training for the same block, and the frame of the head targets. It checks
that the last forecaster layer of a frozen pass computes the outputs of the query tokens only, that the head decodes
only the latents that the loss reads, and that the parts of the losses CSV add up to `l_joint`. The checks of the blocks and of a pass of the
score also run at 4,096 values. `tests/test_window.py` checks `--window`: the flag at 4,096 values,
its limits, the left padding and the synthetic rows. One training step, the rows of the head, one
B4 pass and the cut of the context run at 2,048 values.
`tests/test_timestral_blocks.py` checks each block of Timestral against its definition, and that
the attention runs a fused kernel on the CPU and on a GPU. It also checks the intervals of the time
masks, and a layer that gives the outputs of the query tokens only. The check of the intervals also uses a past
covariate row of the rollout. Its keys stop at its blank latents after the context. `tests/test_defaults.py` checks
the defaults and the paper commands.
`tests/test_schedule.py` checks `--schedule`: `constant` and `cosine` keep the rates of before `linear`, `linear`
gives the rates of its example, and a resume that changes a linear decay stops with an error. It also trains runs
with 2 stops, one of them in the warmup, and compares each rate with the rate of a run with no stop. It also checks
`--schedule` of `train_head.py`. With no flag, each head keeps the rate of each step of the code before the flag. With
`linear`, the rate is the rate of the head at the end of the warmup, one half of it at the middle of the decay, and 0 at
step `--steps`. A head run of 4 steps on the corpus of the tests gives these rates, and its saves record the schedule
and `--steps`. A head `--resume` with another `--schedule` or `--steps` than its save stops with an error, and a save
with no record of the 2 flags resumes as before.
`tests/test_init_from.py` checks `--init-from`: the first pass is that of the saved model, with its teacher, and the
AdamW, the rates, the stream and the row counts are new. The first pass is also that of the saved model on the rows of
a series with a covariate, with the variate attention. A restart with the same flags and `--resume` gives the rates and
the weights of a run with no stop. A save of another model stops the run, and so does a `--resume` of a save with
another `--init-from`. A save of a window of 64 values starts a run of 128 values with all its weights, and the saves of
this run have the window and the forecast block of the command. It also checks the example of the second stage and the
rows of its step, and the rows of a step at window 32,768 and batch 64.
`tests/test_gpu_generator.py` checks the generator of the GPU with no GPU: a generator of the CPU takes its place. A
resume of rows of 3 patches, with forecast blocks of 1 or 2 patches, gives the draws, the blocks and the weights of a
run with no stop. With `--reseed-gpu`, or from a save with no state, the generator starts again from `--seed`.
`tests/test_score.py` checks the terms of `summary.txt`.
`tests/test_covariates.py` checks `--covariates` and `--rep-positive`: the rows of a draw (one
series, one start, the roles), the padding rows, the share of the past covariate rows on the full
index, the batches of before with no flag, the variate mask, and the leak test: the gradient of the
forecasts of a target block to the covariate values from the start of that block on is 0. It also
checks the anchors of L_align, the constant positive of L_rep against a direct computation, a
training, the head, and the multivariate score of a series with a covariate. It also checks one step
of the contrastive loss with the covariates, with and without the representation pair: the
gradients are finite, the parts of `l_joint` add up to it, a past covariate row is an anchor h_t
only, and its h gets a gradient. It also checks 5 special conditions. A padding row gets no loss
and no gradient, with `--loss align` and with `--loss contrastive`. This check runs with the 2 rules
of the values that are not observed. With the rules before #518, a row of zeros only does not move
the start of the blocks of its series. The query tokens of a row that starts after its series are
finite. A mixup step keeps the rows, the roles and the series ids of the draws. With the rules
before #518 and a row that starts after its series, the gradient of `forecast_query` stays below 10 times its gradient
with no late start, in each of 3 AdamW steps. Each AdamW state stays finite after step 3.
`tests/test_missing.py` checks the rules of the values that are not observed (#518). It checks the
NaN of a window, and the statistics, the flags and the input of the input block. It checks a series
that starts with zeros, and the mask of the mixup and of the crossfade. It checks the targets of the
head and the context of the score. With `--late-queries on`, a query token of a row that starts
after its series stays active, and the variate attention of a score pass reads it. With the default `off`, the token
is off, as with the rules before #518. The EWMA reads the observed values
only. A save before #518 trains its head and scores with the numbers of the code of commit
3931095a. The series of this check have missing values and leading zeros. A `--resume` keeps the
rules of its save, and an `--init-from` starts a run with the rules of Timestral.
`tests/test_local_copy.py` checks that the download of a local copy reads the revision of the package index,
and each file of the index.
`tests/test_synthetic_only.py` checks a run on synthetic rows only: the rows of the mix of
`synthetic8h_const`, the error of a mix that does not fit in the batch, no read of the stream, and
one batch of 8,192 values against the digests of timestral-reproduction. It also checks that a
resume makes new synthetic rows, that a resume with real rows reads the same rows as the code of commit c380ef2b (with 0
in place of NaN), and that the run refuses `--covariates`.
`tests/test_sigreg_time.py` checks SIGReg on the time axis (`--sigreg-t`) against a loop of `loss.sigreg` over the
rows, with the same projections: the value and the gradient. The padding and the rows with 0 or 1 real latent are out of
the term. The term reads the projections of SIGReg on h and draws no random number of its own.
`tests/test_sigreg_batch.py` checks SIGReg on the batch axis (`--sigreg-batch`) in the same way, with a loop of
`loss.sigreg` over the patches. A torch copy of `kernels.ecf` checks its one call of the kernel on the CPU.
`tests/test_sigreg_residual.py` checks SIGReg of the forecast residual (`--sigreg-residual`): the blocks of 1 patch
with no random draw, the forecast at the horizon 1 against `model.forecast_block`, the target variance, the
projections, no gradient into the forecaster, and no change of r with the scale of h.
`tests/test_sigreg_f.py` checks `--sigreg-f-t` and `--sigreg-f-batch`: the 2 terms read f before the sphere. They
change with the scale of the RMSNorm of the forecaster, and their gradient reaches it.
`tests/test_lambda.py` checks `--lambda`: λ = 1/2 gives half the loss of `--align-weight 0.25` bit for bit, with the
same terms, and λ = 1/41 gives the default loss divided by 41. It also checks the weights that the flag sets, and each
refusal.
`tests/test_teacher_none.py` checks `--teacher none`: the gradient of L_align goes into its target, the model has no
teacher, and each refused flag stops the run. A run on the CPU saves, loads with `model.load_backbone` and resumes, on
synthetic rows only and with `--covariates` on the corpus of the tests.
`tests/test_speed.py` measures the steps per second of the default model on a GPU, with 8 rows: the mean rate of the
steps 4 to 6 must be 1 step/s or more. The load of the host can make a measurement slow: when the rate is below the
bound, the test measures it again, with 4 measurements in total at most. The test allocates 648 MiB of GPU memory at its
peak. It also checks the fast step of `--arch timestral`: no wait for the GPU in its forward and backward, the same
forecast blocks, the same values in the losses CSV, a compiled layer that changes the numbers less than the bf16
rounding, no gradient checkpoint around the compiled layers, and a compiled head that changes the loss and the
gradients by at most 2 times the difference of the eager head with TF32 and in float32 (the loss by 1e-6 more). The
compiled head reads 2 counts of latents with one compile, and a head run takes segments that
grow in the memory cache of torch.
The check of no wait also runs on the contrastive loss and the parts of its losses CSV, with and without the
representation pair.
`tests/test_kernels.py` checks the fused kernels against the torch code, also in a whole step: the values, the gradients,
and no wait for the GPU in the forward and the backward of the losses. It also checks the frozen passes of a head step
and of B4 with the fused attention, and a head step of `train_head.py` that runs it. The check of B4 also runs in
`--mode multivariate`, with a past covariate row. It also checks the series negatives and the
sums of SIGReg against float64: latents near each other at tau 0.1 and 0.3, and sums that cancel. It checks SIGReg on
the time axis and on the batch axis with the fused kernels, and a step of `--teacher none --sigreg-t 1` and of
`--teacher none --sigreg-h 0 --sigreg-batch 1`, and a step with the 4 terms of RSphere (#528). The GPU tests do
not run on a machine with no GPU. The first run on a machine compiles their kernels and graphs: at nice 19 on elisa,
it takes more than 15 minutes. Later runs read the caches of Triton and of torch.compile. `TRITON_INTERPRET=1
CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_kernels.py` runs the kernels with no GPU, in the interpreter of
Triton (about 5 minutes).

## Code Exploration

Use `codegraph` to explore and read code, queryable from the CLI — see `codegraph --help`.

```
codegraph explore <query>      # symbols' source + call paths, one shot
codegraph node <symbol|file>   # one symbol's source + callers
codegraph callers/callees <symbol>
codegraph impact <symbol>      # blast radius (--depth)
codegraph query <search>       # symbol search (--kind, --json)
codegraph affected [files...]  # which tests a change touches
codegraph status               # incl. pending-sync check
```

## License

This code is provided for research purposes. While the code can be used freely, **citation is required** when using this work in academic publications or research.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{contrastive_forecasting,
  title={Contrastive Forecasting: A Contrastive Learning Approach to Time Series Forecasting},
  author={Jeremy Cochoy},
  year={2025},
  url={https://github.com/jeremycochoy/contrastive-forecasting},
  note={Research code for contrastive learning in time series forecasting}
}
```

## Contact

For questions about this research code, please contact [jeremy dot cochoy at gmail dot com].
