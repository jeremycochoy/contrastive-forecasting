# Ablation plan of the new base model (cf#513), draft of 2026-12-21 (the file to start it on many machines)

The user chooses the base model after the comparison of [C], [C] + L_rep, [E] and [E+Lrep] (the user, 2026-12-21
14:0x UTC: «Once you have more data about [C] vs [C]+Lrep and about sphere, let me know, so that I can decide which
"base model" we use for the ablation.»). The rows follow Table 2 of the paper (paper/sections/ablation.tex), with
[E+Lrep] as the reference in this draft. Each row: the FLAGS of the reference with one change, 80k steps, D2Z 15k
heads, the Timestral decode at the contexts 32,768, 8,192 and 1,024.

| # | Part (paper Table 2) | In [E+Lrep]? | Ablation run | Change |
|---|---|---|---|---|
| 0 | Reference | n/a | [E+Lrep], and a second seed | `--seed 2` |
| 1 | Forked ARMA series | yes | no ARMA | `--arma-ratio 0` |
| 2 | Crossfade series | yes | no crossfade | `--crossfade-ratio 0` |
| 3 | Mixup 0.3 | yes | no mixup | `--mixup-p 0` |
| 4 | EWMA normalisation | no (Timestral norm) | add EWMA | `--norm ewma` |
| 6 | GRU patch embedding | no (Timestral) | add GRU | `--patch-embedding gru` |
| 7 | Latent sphere on h and f | yes | no sphere = [C] + L_rep (trained) | `--latent-sphere false` |
| 8 | Depthwise causal conv | yes (kernel 3) | no conv | `--conv-kernel 0` |
| 9 | DropKey | no | add DropKey 0.1 (the user, 14:0x UTC: «We said dropkey to 0.1») | `--dropkey 0.1` |
| 10 | Dropout 0.1 | no | add it (no torch.compile: slower) | `--dropout 0.1` |
| 11 | EMA teacher | yes (ramp) | student targets | `--ema-tau 0` |
| 12 | SIGReg on e | yes | no SIGReg on e | `--sigreg-e 0` |
| 13 | SIGReg on h | yes | no SIGReg on h | `--sigreg-h 0` |
| 14 | L_rep | yes | no L_rep = [E] (training) | `--rep-weight 0` |
| 16 | EMA teacher and L_rep | yes | both removed | `--ema-tau 0 --rep-weight 0` |
| 17 | SIGReg on e and on h | yes | both removed | `--sigreg-e 0 --sigreg-h 0` |
| 18 | EMA ramp 0.99995 to 1 (the user, 14:0x UTC) | yes | constant momentum 0.99995 | `--ema-schedule constant` |

Notes: L_rep of [E+Lrep] has the weight 1 and no trivial positive. The reference of the paper had 0.1 with the
positive pair. The composite rows of the data mix have no row of the paper. Each change parses with the code of run C
(e2c14843). The runs use the sphere commit (f2c21236 or later).

## The start of the ablation (UTC, 2026-12-22)

- The reference: [E+Lrep] (the user, 12:1x: «Yes we pick [E+Lrep] as our reference, so we need a second seed.»).
  The ablation starts now (the user: «Ok, we have waited long enough. [...] So, we will start the L_Align ablation.»).
- Row 5 (the time-scale embedding) is out of the plan (the user, 12:1x: «Remove: 5 Time-scale embedding»).
- Row C2 (the matched negatives only) is out of the contrastive draft (the user, 12:17:40: «remove C2 [...] that I
  didn't asked»).
- Rows to train: 0 (the second seed), 1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13, 16, 17 and 18: 15 runs. Rows 7 and 14 are
  trained ([C] + L_rep and [E]).

## The changes of the user to the paper table (UTC, 2026-12-21)

- 13:58:21: «In the ablation table, add a line for constant EMA.» Row 18.
- 14:02:07: «DropKey 0.7 => We said dropkey to 0.1». Row 9 adds DropKey 0.1.
- 14:02:49: «15 L_align at distances 1–4 [...] => We said we delete this line.» Row 15 is out of the plan (the row
  numbers keep those of the paper).
- The base model: open. The user decides it after the comparison of [C], [C] + L_rep, [E] and [E+Lrep] at 80k.
- The base model, 22:46:15: «if the order is stable then we know we go with the sphere version and LRep. but if not
  clear, then there is questions and we need to wait for me tomorow morning.» Stable: at 80k, [E+Lrep] beats [E] in
  GM-CRPS at all 3 contexts, and its GM-MASE is not worse beyond the noise.
- The start, 22:49:37: «I start the ablation tonight: => No not before my human review, unfortuntely.» The ablation
  starts only after the human review of the user, whatever the order at 80k.
- The choice, 22:50:35: «Because, depending of the dynamic, I may still want to pick the no sphere. I don't know.
  Sphere sounds intellectualy legitimte but th enumber will speak themself. THe shape of the trajectories may matter
  too. SO I can't delegate this.» The base model ([C] + L_rep or [E+Lrep]) is the choice of the user alone, from the
  numbers and the shape of the score trajectories over the 5 stops.
- The 4 runs, 23:08:34: «I guess the [C], [C]+Lrep, [E], [E]+LRep can all 4 be in the ablation study. Where will
  depend on who I pick as the starting point for the other ablation. Which will likely be the model that looks the
  best in term of performance and curve, but it needs human review, yes» With either reference, the other 3 runs give
  the rows of the sphere, of L_rep and of both, with no new training.
- The head stops (14:0x and 14:2x UTC): «What are our head stops? just checking if we need the 5 stops», then «isn't
  maybe 10, 20, 40, 80 more reasonable? Hum... I guess we can keep 60k now and probably remove the head for the
  ablation table.» Then (14:3x UTC): «The reference will already exists. SO only the secnd seed. Yes all the table
  will probably have this 4 heads. We still keep the checkpoints in case we need later.» Thus: the runs of
  2026-12-21 keep 10k, 20k, 40k, 60k and 80k. Each new run of the table (the 15 rows and the second seed) gets
  heads at 10k, 20k, 40k and 80k. Every save stays (S3), so that a head of another step can train later.

## Count and cost (RTX 5090 at 0.727 USD per GPU-hour, the speed of [C] + L_rep: 3.17 steps/s)

- 15 rows to train (rows 7 and 14 are runs of 2026-12-21) and the second seed of the reference: 16 runs.
- The trainer about 5.10 USD, a head and its 3 scores about 1.79 USD. With the 4 heads (10k, 20k, 40k, 80k):
  about 12.30 USD a run, about 196 USD for the 16 runs.

## Paper note

The note of the user of 2026-12-21 19:59:10 UTC on the size of a Timestral baseline (one of our 2 modules, not both)
is in the repository: `paper/notes/next_update.md` (commit 78a24e10 on the branch of PR #523). It goes into the next
update of the paper, with the ablation and the comparison with Timestral.

## The contrastive ablation (draft, 2026-12-22)

The reference: blue with the sphere (`timestral_w32768_d256h8_tau25_cw20_cov_sphere_p16_scratch_emaramp_b64_fb64_d2z80k`,
code f2c21236): the backbone of [E] with the contrastive loss (weight 20, tau 2.5, SIGReg 0.025 on e and 0.25 on h),
with the representation pair. The table has the rows of the contrastive loss only: the rows of the data mix, the
convolution and the embeddings are in the table of L_align. The user chooses the rows to train.

| # | Part | Ablation run | Change | State |
|---|---|---|---|---|
| C0 | Reference | blue with the sphere | none | trained (5 stops) |
| C1 | Representation pair | none | `--representation-pair false` | trains on cf-513av (the user, 2026-12-22 11:5x UTC) |
| C3 | Both: orange | matched negatives and no representation pair | both changes | trained (5 stops) |
| C4 | Latent sphere | none | `--latent-sphere false` | to train |
| C5 | EMA teacher | student targets | `--ema-tau 0` | to train |
| C6 | SIGReg on e and on h | both removed | `--sigreg-e 0 --sigreg-h 0` | to train |
| C7 | EMA ramp 0.99995 to 1 | constant momentum 0.99995 | `--ema-schedule constant` | to train (the user, 2026-12-22 12:14:34 UTC: «Add constant ema in the Contrastive ablation.») |

C1 and C3 (orange) give the effect of the representation pair. [SC64] and [SC128b] (blue at 3 + 3 layers) serve the scaling law of the
contrastive loss, not this table.
