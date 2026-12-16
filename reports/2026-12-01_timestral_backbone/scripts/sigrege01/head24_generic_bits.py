"""The generic kernel of kernels.attention keeps its numbers bit for bit (cf#513, the kernels of all heads): the output
and the gradients of q, k and v at the head sizes 16, 32, 64 and 128, in float32 and bf16, with the masks of the 3
passes (the context, the 2 streams, the query tokens only). Run it with each code, then compare the 2 files:

    python3 head24_generic_bits.py <code dir> <out.pt>
    python3 head24_generic_bits.py --compare <a.pt> <b.pt>
"""
import sys

import torch
import torch.nn.functional as F

CASES = [(4, 100, 2, 64), (3, 64, 1, 32), (3, 30, 3, 16), (3, 50, 1, 128), (8, 512, 5, 64)]


def masks(TB, N, T, device):
    """{pass: (Intervals, skip)}: left padding in a quarter of the rows, forecast blocks of 1 to T // 8 patches."""
    g = torch.Generator().manual_seed(2)
    pad = torch.zeros(N, T, dtype=torch.bool)
    rows = torch.arange(0, N, 4)
    pad[rows] = torch.arange(T)[None] < torch.randint(0, T, (len(rows), 1), generator=g)
    valid = TB.key_validity(pad)
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, max(T // 8, 1), g)
    valid, anchor, active = valid.to(device), anchor.to(device), active.to(device)
    two = TB.intervals(valid, anchor, active)
    return {"context": (TB.intervals(valid), 0), "two": (two, 0), "queries": (two, T)}


def dump(code, out):
    sys.path.insert(0, code)
    import kernels
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {}
    for N, T, heads, head in CASES:
        for name, (iv, skip) in masks(TB, N, T, torch.device("cuda")).items():
            S = iv.start.shape[1]
            g = torch.Generator().manual_seed(4)
            qkv = [torch.randn(N, S, heads, head, generator=g) for _ in range(3)]
            do = torch.randn(N, S - skip, heads, head, generator=g)
            qkv[0] = qkv[0][:, skip:]
            for dtype in (torch.float32, torch.bfloat16):
                q, k, v = (t.to("cuda", dtype).requires_grad_(True) for t in qkv)
                o = kernels.attention(q, k, v, *iv)
                grads = torch.autograd.grad(o, (q, k, v), do.to("cuda", dtype))
                result[(N, T, heads, head, name, str(dtype))] = [t.detach().cpu() for t in (o, *grads)]
    torch.save(result, out)
    print(f"{out}: {len(result)} cases")


def compare(a, b):
    x, y = torch.load(a), torch.load(b)
    same = [key for key in x if key in y and all(torch.equal(s, t) for s, t in zip(x[key], y[key]))]
    print(f"{len(same)} of {len(x)} cases bit for bit (the output and the 3 gradients)")
    for key in x:
        if key not in same:
            print("differs:", key, [float(F.l1_loss(s.float(), t.float())) for s, t in zip(x[key], y.get(key, []))])


if __name__ == "__main__":
    compare(*sys.argv[2:4]) if sys.argv[1] == "--compare" else dump(*sys.argv[1:3])
