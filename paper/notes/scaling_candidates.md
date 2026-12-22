# Candidates for a larger model (cf#513)

The user, 2026-12-21 13:28:05 UTC: «Keep in memory the muP, RMSNorm, of Q and K, in a side file as candidate if issue
when scaling models bigger. We are training in half precision like we used to do with the old archi? if yes, tha'ts
good, we get the speedup without the complexity of Q and K rms norm.»

The Timestral backbone (`--arch timestral`, code e2c14843) turns these 3 parts of our earlier blocks off. Use them
when a larger model shows loss spikes, a divergence, or a learning rate that does not transfer from a smaller width.

| Part | Flag | Note |
|---|---|---|
| muP | `--mup true` | needs `--heads` that divides 16, for example `--heads 8` |
| RMSNorm of Q and K | `--qk-norm true` | on each head |
| RMSNorm of the attention output | `--attn-out-norm true` | |

The runs of the Timestral backbone train in bf16 (`precision` bf16 of the loss recipes), with torch.compile, as our
earlier backbone. The patch embedding and the sphere compute in fp32.

## SIGReg weight and the width (candidate, not used)

The user, 2026-12-22 12:10:46 UTC: «Keep somewhere in note that maybe it make sense to adjust the sigreg coefficient
when the dimension change because the sphere change size. But we won't do it now because it takes a lot of time for a
very small change.»

- In our code (loss.py `sigreg`, about line 331), SIGReg tests the projections against N(0, 1/K) over the
  frequencies ±6√K, with K the latent width. For latents of the same shape, its value is √K times a value that does
  not depend on K. At width 512 it is √2 times its value at width 256. From 192 to 256 it grew by 1.15.
- The cosine losses (L_align, L_rep) do not change with the width. Thus with fixed weights, the weight of SIGReg
  against L_align grows with √K.
- The candidate: multiply SIGReg by √(K_base / K), with K_base the width of the base run (256 for [E]). It equals 1 at
  the base, thus the base run stays bit for bit.
- Not used in [F] and [F+Lrep] (the user, 11:49:56 UTC: «This is a study to compare two runs. Changin more add
  confounding factors.»). LeJEPA keeps one weight for all sizes, but its SIGReg compares the projections with a fixed
  N(0, 1) and has no √K factor.

## A scaling plan for later (not now)

The user, 2026-12-22 12:11:47 UTC: «Keep also somewhere in some notes that I suspect for best scaling, we should take the small
L_Align model that did way better than expected on our scaling law, and start from a muPDepth or CompleteP from this
one, then scale back to our usual size and confirm it's better, then scale higher to unseen size. But we won't do this
now because our priority isn't scaling. it's finishing the paper and then reusing what we learned for an other
project.»

The plan, in order:
1. The base: the small L_align run that did better than the fit of the scaling law: [S64] (3 + 3 layers, width 64,
   4 heads of 16) or [S128] (3 + 3 layers, width 128, 8 heads of 16). The user did not name it.
2. muP with that run as its base, with the depth rule of CompleteP (the code: --mup true with --mup-base-width and
   --mup-base-layers, commit 3f3945b4 and later).
3. Scale back to our usual size (6 + 6 layers, width 256) and confirm that it beats [E].
4. Then scale to sizes that we did not train.

The priority now: finish the paper, then reuse what we learned in another project.
