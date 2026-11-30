"""Compare the batches of the older data paths of 2 code folders, bit for bit (#489).

The paths: forked ARMA with and with no crossfade rows and triplets, composite with no
crossfade row, and periodic. Each path makes 3 batches (values and labels) in a process of
its code folder. The digests of the 2 folders must be equal. The real rows are random
windows, one in four with left zero padding.

Usage: python3 check_old_paths.py <code folder> <code folder>
"""
import hashlib
import json
import subprocess
import sys

import numpy as np

SEED, WINDOW = 20260520 + 10_000, 1024


def real_rows(n, emit_labels):
    """3 batches of ``n`` real windows, with labels when ``emit_labels``."""
    import torch
    rng = np.random.default_rng(1)
    for _ in range(3):
        x = torch.from_numpy(rng.standard_normal((n, WINDOW, 1)).astype(np.float32))
        x[::4, :300] = 0.0
        yield (x, torch.full((n,), 7), torch.full((n,), 4)) if emit_labels else x


def paths():
    """{name: loader} of the older paths, at the batch of dark green (256)."""
    from src import dataloader as dl
    common = dict(repo_id=None, batch_size=256, C=1, seed=SEED, real_rows=real_rows)
    out = {}
    for labels in (True, False):
        for cross, triplets in ((0.0, 1), (0.0, 0), (0.1, 0), (0.1, 1)):
            for padding in (True, False):
                name = f"forked-arma crossfade {cross} triplets {triplets} padding {padding} labels {labels}"
                out[name] = dl.create_mixed_forked_arma_dataloader(
                    mix_ratio=0.0078125, T_raw=4096, crossfade_ratio=cross, cross_triplets=triplets,
                    zero_padding=padding, emit_freq_ids=labels, **common)
        for mix in (0.1, 0.5):
            out[f"composite mix {mix} labels {labels}"] = dl.create_mixed_composite_dataloader(
                mix_ratio=mix, T_raw=WINDOW, emit_freq_ids=labels, **common)
            out[f"periodic mix {mix} labels {labels}"] = dl.create_mixed_periodic_dataloader(
                mix_ratio=mix, T_raw=WINDOW, emit_freq_ids=labels, **common)
    out["composite mix 1.0 T_raw 4096"] = dl.create_mixed_composite_dataloader(
        mix_ratio=1.0, T_raw=4096, emit_freq_ids=True, **dict(common, batch_size=8))
    return out


def digest(loader):
    """The SHA-256 of the first 3 batches of a loader, values and labels."""
    sha, batches = hashlib.sha256(), iter(loader)
    for _ in range(3):
        batch = next(batches)
        for tensor in batch if isinstance(batch, tuple) else (batch,):
            sha.update(str(tuple(tensor.shape)).encode() + tensor.numpy().tobytes())
    return sha.hexdigest()


def digests(code):
    """{path: digest} of a code folder, made in a process of its own."""
    out = subprocess.run([sys.executable, __file__, "--digests", code], check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out)


def main():
    if sys.argv[1] == "--digests":
        sys.path.insert(0, sys.argv[2])
        print(json.dumps({name: digest(loader) for name, loader in paths().items()}))
        return 0
    one, two = (digests(code) for code in sys.argv[1:3])
    for name in one:
        print(f"{'EQUAL' if one[name] == two[name] else 'DIFFERENT'}  {one[name][:12]}  {name}")
    same = sum(one[name] == two[name] for name in one)
    print(f"{sys.argv[1]} and {sys.argv[2]}: {same} of {len(one)} paths EQUAL bit for bit")
    return 0 if same == len(one) else 1


if __name__ == "__main__":
    sys.exit(main())
