"""The 3 setups of the second speed round (#513): the flags of train.py, the save and the batches of each one. The other
scripts of this folder read them from a working folder with code/<name>/ (the code folders), saves/ and
batches_real.pt."""
import sys
from types import SimpleNamespace

import torch

ALIGN = ("--arch timestral --query-tokens --window 8192 --rep-weight 1 --rep-positive constant --ema-schedule constant "
         "--seed 0")
SYNTHETIC = " --arma-ratio 0.015625 --composite-ratio 0.4921875 --crossfade-ratio 0.4921875"
SETUPS = {
    # L_align on synthetic rows: the run timestral_w8192_align_rep1c_synth, at its save 120k.
    "align": dict(flags=ALIGN + SYNTHETIC, save="saves/align_120k.pth"),
    # The second stage: L_align on 204 real rows with covariates, 26 composite rows and 26 crossfade rows.
    "real": dict(flags=ALIGN + " --covariates --composite-ratio 0.1 --crossfade-ratio 0.1", save="saves/align_120k.pth",
                 batches="batches_real.pt"),
    # The contrastive run timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth, at its save 75k.
    "contrastive": dict(flags="--arch timestral --query-tokens --window 8192 --loss contrastive --contrastive-weight 20 "
                              "--sigreg-e 0.025 --sigreg-h 0.025 --tau 2.5 --forecast-negatives matched "
                              "--representation-pair false --ema-schedule constant --seed 0" + SYNTHETIC,
                        save="saves/contrastive_75k.pth"),
}


def load_code(folder):
    """The modules of a code folder."""
    sys.path.insert(0, str(folder))
    import data
    import kernels
    import loss
    import model
    import train
    return SimpleNamespace(data=data, kernels=kernels, loss=loss, model=model, train=train)


def cycle_batches(code, path):
    """train.main of the code reads the batches of the file in a cycle, in place of its stream."""
    kept = torch.load(path)
    code.data.batches = lambda *a, **k: (tuple(t.clone() for t in kept[i % len(kept)]) for i in range(10 ** 9))
