"""cf#528: how the SIGReg terms on h along T and along B change with the scale of h, on the encoder latents of a save.
h [64, 2,048, 64]: the 64 windows of latent_position.py (windows.npz of its work folder), times a factor s. The batch term
reads the 64 windows at each patch (64 latents in each group, as a batch of 64 rows of one channel). The time term reads
the 2,048 patches of each window. For s = 0.5, 1 and 2: the mean square of s h per coordinate, each term, and its slope
with respect to the root mean square of s h (as the slope of sigreg_scale_check.py). On the CPU, in float32:
    python3 sigreg_scale_on_latents.py <code folder> <work folder> <out csv> <run>:<stop k>=<save> [...]
"""
import csv
import sys

import torch

import latent_position

FACTORS, CHUNK, DIRECTIONS = (0.5, 1.0, 2.0), 8, 1024


def encoder_latents(model, latents, path, windows):
    backbone = model.load_backbone(path, "cpu", "fp32")
    with torch.no_grad():
        return torch.cat([latents.encoder_latents(backbone, windows[i:i + CHUNK], "H").float()
                          for i in range(0, len(windows), CHUNK)])


def term_and_slope(term, h, factor, projections):
    scale = torch.tensor(factor, requires_grad=True)
    z = (h * scale)[:, :, None, :]
    value = term(z, torch.zeros(z.shape[:3], dtype=torch.bool), a=projections)
    slope, = torch.autograd.grad(value, scale)
    return value.item(), slope.item() / h.pow(2).mean().sqrt().item()


def rows_of(run, stop, h, loss):
    projections = loss.projections(h, DIRECTIONS)
    for factor in FACTORS:
        batch = term_and_slope(loss.sigreg_batch, h, factor, projections)
        time = term_and_slope(loss.sigreg_time, h, factor, projections)
        yield {"run": run, "stop_k": stop, "factor": factor,
               "h_sq_per_coordinate": f"{(factor * h).pow(2).mean().item():.4f}",
               "sigreg_batch": f"{batch[0]:.4f}", "sigreg_batch_slope": f"{batch[1]:+.4f}",
               "sigreg_time": f"{time[0]:.4f}", "sigreg_time_slope": f"{time[1]:+.4f}"}


def write(out, rows):
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(code, work, out, saves):
    sys.path.insert(0, code)
    import latents
    import loss
    import model
    torch.manual_seed(0)
    windows, _ = latent_position.take_windows(work)
    windows = windows[..., None] if windows.dim() == 2 else windows
    rows = []
    for spec in saves:
        tag, path = spec.split("=", 1)
        run, stop = tag.split(":")
        for row in rows_of(run, stop, encoder_latents(model, latents, path, windows), loss):
            print(row, flush=True)
            rows.append(row)
    write(out, rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
