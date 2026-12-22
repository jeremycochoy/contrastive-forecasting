"""The latents of a backbone of train.py for a batch of windows (issue #525).

layer_states gives the state of the last context token of each window after each encoder layer, then h, the output of
the encoder (score.encode). The pass is the B4 pass of score.py up to h: the normaliser of the backbone, its patches,
then its encoder. A forward hook on each encoder layer keeps the state of the last token.

window_id gives the identity of a window: identical windows get the same identity. save_latents and load_latents write
and read the folder of the latents of a run: one array for each model, labels.csv and meta.json.
"""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data
import model as M
import score


@torch.no_grad()
def layer_states(backbone, x, freq):
    """[n, L + 1, H] float32: the state of the last context token of each window after each of the L encoder layers,
    then h. ``x`` [n, T_raw, 1]: the windows, as score.context gives them with the missing rule of the backbone.
    ``freq``: the frequency of the windows, for the label embeddings of a backbone that reads them."""
    states = []
    keep = lambda module, inputs, out: states.append(out[:, -1].float())
    hooks = [layer.register_forward_hook(keep) for layer in backbone.transformer.encoder_layers]
    try:
        h = encoder_latents(backbone, x, freq)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(states + [h[:, -1].float()], dim=1)


def encoder_latents(backbone, x, freq):
    """h [n, T, H]: the latents of the encoder for the windows ``x`` [n, T_raw, 1], as Forecaster.b4 of score.py
    computes them."""
    n, T_raw, _ = x.shape
    norm = backbone.rev_norm
    x_norm = norm(x, T_raw) if isinstance(norm, M.MeanStdNorm) else norm(x)
    pad = M.patch_padding(norm.pad_mask, backbone.W)
    ids = [torch.full((n,), i, dtype=torch.long, device=x.device) for i in data.freq_labels(freq)]
    return score.encode(backbone, backbone.inputs(x_norm, *ids, pad=norm.pad_mask), pad)


def window_id(x):
    """The identity of a window x [T]: the first 16 hex characters of the SHA-256 of its float32 values. Each value
    that is not finite counts as the same NaN."""
    values = np.where(np.isfinite(x), x, np.nan).astype(np.float32)
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:16]


def file_sha256(path, chunk=2 ** 24):
    """The SHA-256 of the file ``path``, in hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(chunk), b""):
            digest.update(part)
    return digest.hexdigest()


def save_latents(folder, arrays, labels, meta):
    """Write the latents of a run into the new folder ``folder``: <name>.npy for each array of ``arrays`` ({name:
    [windows, ...]}), labels.csv (``labels``, one line for each window) and meta.json (``meta``). The files go into a
    temporary folder beside ``folder``, which then takes the name ``folder``. Thus no folder mixes 2 runs, and a save
    that stops leaves no ``folder``."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} exists: give a new folder")
    folder.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{folder.name}.", dir=folder.parent))
    try:
        for name, array in arrays.items():
            with open(temporary / f"{name}.npy", "wb") as f:
                np.save(f, array)
        labels.to_csv(temporary / "labels.csv", index=False)
        (temporary / "meta.json").write_text(json.dumps(meta, indent=1))
        os.chmod(temporary, 0o775)   # mkdtemp gives 0o700
        os.rename(temporary, folder)   # rename replaces an empty folder: the check above refuses all folders
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_latents(folder, names):
    """(labels, {name: array float64}): the files of save_latents. Stop when an array does not have the rows of
    labels.csv, or has a value that is not finite."""
    folder = Path(folder)
    labels = pd.read_csv(folder / "labels.csv", keep_default_na=False)
    arrays = {name: np.load(folder / f"{name}.npy").astype(np.float64) for name in names}
    for name, array in arrays.items():
        if len(array) != len(labels):
            raise ValueError(f"{folder}/{name}.npy: {len(array)} rows, labels.csv: {len(labels)} rows")
        if not np.isfinite(array).all():
            raise ValueError(f"{folder}/{name}.npy: {np.size(array) - np.isfinite(array).sum()} values not finite")
    return labels, arrays
