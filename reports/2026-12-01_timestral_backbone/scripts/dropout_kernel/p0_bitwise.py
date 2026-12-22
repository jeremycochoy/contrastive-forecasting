"""cf#513: at dropout 0, kernels.attention of the code gives the output and the gradients of the kernels of an older
commit to the bit, in bf16, at 8 heads of 32 (width 256), of 24 and of 64, with the masks of the 3 passes of a training
step at T = 2,048 patches. The kernels of the older commit load from git with another name for their custom operation.

    python3 p0_bitwise.py --code <dir of the new kernels.py> --old <commit>
"""
import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def old_kernels(code, commit):
    """The kernels.py of the commit, as a module with the custom operations under another name."""
    text = subprocess.run(["git", "-C", code, "show", f"{commit}:kernels.py"], capture_output=True, text=True,
                          check=True).stdout
    path = Path(tempfile.mkdtemp()) / "old_kernels.py"
    path.write_text(text.replace('"contrastive_forecasting::attention', '"old_contrastive_forecasting::attention'))
    spec = importlib.util.spec_from_file_location("old_kernels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def passes(TB, N, T, device):
    """{pass: (Intervals, skip, S)} of a step: the encoder, the 2 streams of the forecaster, its last layer."""
    g = torch.Generator().manual_seed(0)
    pad = torch.zeros(N, T, dtype=torch.bool)
    pad[0] = torch.arange(T) < 700
    valid = TB.key_validity(pad)
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, 64, g)
    active = TB.reading_queries(anchor, active, valid)
    valid, anchor, active = valid.to(device), anchor.to(device), active.to(device)
    two = TB.intervals(valid, anchor, active)
    return {"context": (TB.intervals(valid), 0, T), "two": (two, 0, 2 * T), "queries": (two, T, 2 * T)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True)
    p.add_argument("--old", required=True)
    a = p.parse_args()
    sys.path.insert(0, a.code)
    import kernels as new
    import timestral_blocks as TB
    old, device, g = old_kernels(a.code, a.old), torch.device("cuda"), torch.Generator().manual_seed(1)
    for heads, head in [(8, 32), (8, 24), (8, 64)]:
        for name, (iv, skip, S) in passes(TB, 4, 2048, device).items():
            qkv = [torch.randn(4, S, heads, head, generator=g).to(device, torch.bfloat16) for _ in range(3)]
            qkv[0] = qkv[0][:, skip:].contiguous()
            w = torch.randn(4, S - skip, heads, head, generator=g).to(device, torch.bfloat16)
            outs = []
            for fn in (old.attention, new.attention, lambda *x: new.attention(*x, None, 0.0)):
                q, k, v = (t.clone().requires_grad_(True) for t in qkv)
                out = fn(q, k, v, *iv)
                outs.append([out.detach(), *torch.autograd.grad(out, (q, k, v), w)])
            same = all(torch.equal(x, y) for other in outs[1:] for x, y in zip(outs[0], other))
            print(f"{heads} heads of {head}, {name:8s}: the output, dQ, dK and dV equal to the bit: {same}")


if __name__ == "__main__":
    main()
