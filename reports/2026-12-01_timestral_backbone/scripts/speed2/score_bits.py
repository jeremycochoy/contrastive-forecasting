"""A float32 pass of a save with the code of a folder (#513, the second speed round): the latents of the encoder, roll_out
(score.py, B4) and tiled_queries (train_head.py), on 4 rows of 8,192 values, 2 of them with left padding. uni: each row
is a series of its own. multi: 2 series of a target and a past covariate. Run it in 2 code folders, then compare.

    python3 score_bits.py <code folder> <out .pt> cuda saves/align_120k.pth
    python3 score_bits.py --compare old.pt new.pt
"""
import sys

import torch


def passes(code, device, save):
    sys.path.insert(0, code)
    import model as M
    m = M.load_backbone(save, device)
    g = torch.Generator().manual_seed(0)
    x = 10.0 + torch.cumsum(torch.randn(4, 8192, 1, generator=g), dim=1)
    x[1, :3000], x[2, :7000] = 0.0, 0.0
    x, out = x.to(device), {}
    with torch.no_grad():
        norm = m.rev_norm(x)
        pad = M.patch_padding(m.rev_norm.pad_mask, m.W)
        xr = m.inputs(norm, None, None, pad=m.rev_norm.pad_mask)
        rows = M.Series(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]), device)
        for name, series in (("uni", None), ("multi", rows)):
            h = m.encode(xr, pad, series=series)[0][:, :, 0]
            out[name + " latents"] = h
            out[name + " roll_out"] = m.roll_out(h, ~pad[:, :, 0], 70, series)
            torch.manual_seed(1)
            out[name + " head pass"] = m.tiled_queries(h, pad[:, :, 0], series=series)[0]
    return {k: v.cpu() for k, v in out.items()}


def main():
    if sys.argv[1] == "--compare":
        a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
        for k in a:
            print(f"{k:<18} same bits {torch.equal(a[k], b[k])}, |new - old| / |old| "
                  f"{float((a[k] - b[k]).norm() / a[k].norm()):.1e}")
        return
    torch.save(passes(sys.argv[1], sys.argv[3], sys.argv[4]), sys.argv[2])


if __name__ == "__main__":
    main()
