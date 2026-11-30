# The flags of the data mix of the Timestral composite run

Script: `experiments/2026-04-27_freq-embedding/scripts/train.py`.
Issue: [#489](https://github.com/jeremycochoy/contrastive-forecasting/issues/489).
Source of the mix: `jeremycochoy/timestral-reproduction`, `FracMixLoader` of `timestral_repro/data.py`.

```bash
python3 experiments/2026-04-27_freq-embedding/scripts/train.py ... \
  --gift-pretrain --freq-vocab v2 --batch-size 256 --mixup-p 0.3 \
  --synth-kind composite --mix-ratio 0.1 \
  --crossfade-ratio 0.1 --crossfade-parents all
```

| Flag | Default | Effect |
|---|---|---|
| `--crossfade-parents {real,all}` | `real` | The rows that a crossfade row blends. `real`: two real rows, with `--synth-kind forked-arma`. `all`: two rows of the real rows and the composite rows of the step, with `--synth-kind composite`. |

With `all`, a step has these rows, in this sequence:

1. The real rows: the rows that the other kinds leave.
2. The composite rows: `--batch-size` × `--mix-ratio`, rounded.
3. The crossfade rows: `--batch-size` × `--crossfade-ratio`, rounded.

At batch 256 with the two shares at 0.1, a step has 204 real rows, 26 composite rows and 26 crossfade rows.

## The composite rows

They come from `generate_composite_batch` of `src/synthetic_composite.py` with its defaults, but for two values:

- Their length is the length of the real windows. `--t-raw` has no effect on it. The GiftEvalPretrain stream gives windows of 1,024 values.
- The standard deviation of their trend slopes is 0.003 × 1,024 / length (`composite_slope_std`). This is 0.003 at 1,024 values, the default of the generator, and 0.000375 at 8,192 values. Thus the trend keeps its size at each length.

Each composite row has the frequency id and the seasonality id that the generator draws. These ids are valid in the two frequency vocabularies. The flags of the composite generator (`--enable-pulse`, `--seas-heavy`, `--more-primitives`, `--env-gain-max`) operate as before.

## The crossfade rows

Each one blends two different rows that it draws from the real rows and the composite rows of its step. The blend is `generate_crossfade_batch` of `src/synthetic_crossfade.py`. With `--gift-pretrain`, the left zero padding of a real row stays 0 in the blend (#421). Their two ids are 0 (unknown). There is no triplet.

## The draws

- The composite rows, then the crossfade rows of a step draw from one generator. Its seed is `[synthetic seed, position]`. The synthetic seed is `--synth-seed`, or `--seed` + 10,000. The position is the count of the real rows that the run consumed.
- At step 0 the position is 0. The draws are then those of the synthetic seed alone, as in Timestral. `scripts/check_timestral_batch.py` of `reports/2026-11-29_dark_green_timestral_data/` shows that the batches of the two repositories are equal bit for bit.
- A run that resumes has another position. Thus it draws new synthetic rows, as the stream draws new windows. The other synthetic paths start again at their first draws.
- A thread makes the batches of the next steps while a step trains. The synthetic rows of a batch of 256 take about 23 ms of CPU time.

## Limits

- `all` needs `--synth-kind composite` and `--crossfade-ratio` above 0. It refuses `--crossfade-triplets`.
- A step needs 1 real row or more, and 2 or more rows to blend.
- With the default `real`, each earlier command gives the same batches.
