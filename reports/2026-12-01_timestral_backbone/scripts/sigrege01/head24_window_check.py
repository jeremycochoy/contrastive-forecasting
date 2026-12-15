"""The kernels of 8 heads of 24 (kernels.attention, code 384eda78) against the float32 scaled_dot_product_attention with
the mask, on the masks of a window of 32,768 values, cf#513: 2,048 patch tokens a stream and forecast blocks of 1 to 256
patches. The 3 passes of a training step: the encoder ("context"), the forecaster ("two", 2 streams) and its last layer
("queries", the query tokens only). A quarter of the rows have left padding, and the last row is padding only.

The checks of test_attention of tests/test_kernels.py, for the output and the gradients of q, k and v: in float32, to
5e-6 of the float32 torch attention. In bf16, at most 1.5 times the error of the bf16 torch attention. The kernels read
all the rows in one call, the torch attention one row at a time. Exit code 0: PASS, 1: FAIL.

    python3 head24_window_check.py --code /workspace/cf513/code_384eda78 --out head24_w32768.jsonl

On the CPU, the Triton interpreter runs the kernels, and float16 replaces bf16:

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= python3 head24_window_check.py --code <dir> --out <file> --device cpu
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

H, D, PATCH, FORECAST_PART = 8, 24, 16, 8   # the heads at width 192, and PATCH and FORECAST_PART of train.py
LIMIT32, LIMIT16 = 5e-6, 1.5
TENSORS = ("o", "dq", "dk", "dv")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="the directory of kernels.py and timestral_blocks.py")
    p.add_argument("--out", required=True, help="the JSONL file of the results (appended)")
    p.add_argument("--window", type=int, default=32768, help="the values of a window")
    p.add_argument("--batch", type=int, default=16, help="the rows, 3 or more")
    p.add_argument("--memory-mib", type=int, default=4096, help="the most memory of the process on the GPU")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.batch < 3:
        p.error("--batch: 3 or more, thus a row with no padding")
    return a


def write(out, record):
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(out, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def blocks(TB, N, T, block, seed=0):
    """(valid, anchor, active), each [N, T] on the CPU, as in bench_attention_head24.py (step_masks)."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(N, T, dtype=torch.bool)
    rows = torch.arange(0, N, 4)
    pad[rows] = torch.arange(T)[None] < torch.randint(0, T, (len(rows), 1), generator=g)
    pad[-1] = True
    valid = TB.key_validity(pad)
    anchor, active = TB.sample_blocks(TB.first_real(pad) + 1, T, block, g)
    return valid, anchor, TB.reading_queries(anchor, active, valid)


def outputs(fn, q, k, v, do, dtype):
    """[the output, the gradients of q, k and v] of fn(q, k, v) in float32, with the inputs in dtype."""
    q, k, v = (t.detach().to(dtype).requires_grad_(True) for t in (q, k, v))
    out = fn(q, k, v)
    return [t.detach().float() for t in (out, *torch.autograd.grad(out, (q, k, v), do.to(dtype)))]


def check_pass(kernels, TB, masks, name, device, half):
    """{tensor: [the relative error of the fused float32, the fused half and the torch half]} against the torch
    float32, on all the rows of the pass ``name``. A NaN gives the error NaN."""
    valid, anchor, active = masks
    (N, T), two = valid.shape, name != "context"
    S, skip = 2 * T if two else T, T if name == "queries" else 0
    on = lambda *ts: [t.to(device) for t in ts]
    iv = TB.intervals(*on(valid, anchor, active)) if two else TB.intervals(*on(valid))
    g = torch.Generator().manual_seed(4)
    q, k, v = (torch.randn(N, S, H, D, generator=g) for _ in range(3))
    q, k, v, do = on(q[:, skip:], k, v, torch.randn(N, S - skip, H, D, generator=g))
    fused = lambda q, k, v: kernels.attention(q, k, v, *iv)
    fused32, fused16 = (outputs(fused, q, k, v, do, dtype) for dtype in (torch.float32, half))
    sums = torch.zeros(4, 4, dtype=torch.float64)    # [torch float32, fused float32, fused half, torch half] x TENSORS
    for i in range(N):
        row = slice(i, i + 1)
        mask = TB.dhf_mask(*on(anchor[row], active[row], valid[row])) if two else TB.context_mask(*on(valid[row]))
        sdpa = lambda q, k, v: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                              attn_mask=mask[:, None, skip:]).transpose(1, 2)
        exact, torch16 = (outputs(sdpa, q[row], k[row], v[row], do[row], dtype) for dtype in (torch.float32, half))
        for j, e in enumerate(exact):
            sums[0, j] += float(e.double().square().sum())
            for kind, t in ((1, fused32[j][row]), (2, fused16[j][row]), (3, torch16[j])):
                sums[kind, j] += float((t - e).double().square().sum())
    rel = (sums[1:] / sums[0]).sqrt()
    return {tensor: rel[:, j].tolist() for j, tensor in enumerate(TENSORS)}


def peak_mib(device):
    return round(torch.cuda.max_memory_reserved(device) / 2 ** 20) if device.type == "cuda" else None


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, args.code)
    import kernels
    import timestral_blocks as TB
    torch.backends.cuda.matmul.allow_tf32 = False         # the float32 products of the checks
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:    # the memory fraction of torch 2.9 needs a GPU index
        device = torch.device("cuda", torch.cuda.current_device())
    if not kernels.attention_available(device, D):
        raise SystemExit(f"kernels.attention does not run on {device}: a GPU and Triton, or TRITON_INTERPRET=1")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_mib * 2 ** 20 / total), device)
    half = torch.float16 if kernels.INTERPRET else torch.bfloat16      # the interpreter has no bf16
    T = args.window // PATCH
    block = max(1, T // FORECAST_PART)
    write(args.out, {"phase": "setup", "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                     "torch": torch.__version__, "triton": __import__("triton").__version__, "code": args.code,
                     "window": args.window, "patches": T, "block": block, "batch": args.batch, "half": str(half),
                     "configs": [kernels.HEADS_FWD, kernels.HEADS_DQ, kernels.HEADS_DKDV]})
    masks, ok = blocks(TB, args.batch, T, block), True
    for name in ("context", "two", "queries"):
        rel = check_pass(kernels, TB, masks, name, device, half)
        err32 = {tensor: r[0] for tensor, r in rel.items()}
        ratio16 = {tensor: r[1] / r[2] for tensor, r in rel.items()}
        passed = all(e < LIMIT32 for e in err32.values()) and all(x < LIMIT16 for x in ratio16.values())
        ok = ok and passed
        write(args.out, {"phase": "check", "pass": name, "check": passed, "err32": err32, "ratio16": ratio16,
                         "rel": rel, "peak_mib": peak_mib(device)})
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write(args.out, {"phase": "end", "check": ok, "peak_mib": peak_mib(device)})
    print(f"HEAD24 WINDOW {args.window} BATCH {args.batch}: {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
