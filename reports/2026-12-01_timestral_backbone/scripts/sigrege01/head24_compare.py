"""Compare the 3 CPU steps of head24_cpu_steps.sh in 2 out dirs (cf#513): the text of the losses CSV and each tensor
of the final save. Prints "bit for bit" when both are equal, else the largest differences of the values of the CSV and
of the weights.

    python3 head24_compare.py <out dir A> <out dir B>
"""
import csv
import sys
from pathlib import Path

import torch


def losses(out):
    path = Path(out) / "checkpoints" / "w192h8_losses.csv"
    return path.read_text(), list(csv.DictReader(path.open()))


def weights(out):
    return torch.load(Path(out) / "checkpoints" / "w192h8_final.pth", map_location="cpu", weights_only=False)


def tensors(state, prefix=""):
    """{name: tensor} of a save, also in its nested dicts."""
    out = {}
    for key, value in state.items():
        if isinstance(value, dict):
            out.update(tensors(value, f"{prefix}{key}."))
        elif isinstance(value, torch.Tensor):
            out[prefix + key] = value
    return out


def main(a, b):
    (text_a, rows_a), (text_b, rows_b) = losses(a), losses(b)
    wa, wb = tensors(weights(a)), tensors(weights(b))
    same_csv = text_a == text_b
    same_names = wa.keys() == wb.keys()
    same_weights = same_names and all(torch.equal(wa[k], wb[k]) for k in wa)
    print(f"losses CSV: {'the same text' if same_csv else 'different'} ({len(rows_a)} steps)")
    print(f"final weights: {'the same bits' if same_weights else 'different'} ({len(wa)} tensors)")
    if same_csv and same_weights:
        print("bit for bit")
        return
    worst = {}
    for ra, rb in zip(rows_a, rows_b):
        for key in ra:
            try:
                x, y = float(ra[key]), float(rb[key])
            except ValueError:
                continue
            worst[key] = max(worst.get(key, 0.0), abs(x - y), key=abs)
    print("the largest difference of each column of the CSV:",
          {k: f"{v:.3g}" for k, v in worst.items() if v})
    if same_names:
        floats = [k for k in wa if wa[k].is_floating_point()]
        diff = {k: float((wa[k].double() - wb[k].double()).abs().max()) for k in floats}
        name = max(diff, key=diff.get)
        scale = float(wb[name].double().abs().max())
        print(f"weights: the largest difference {diff[name]:.3g} in {name} (its largest value {scale:.3g}), "
              f"{sum(v > 0 for v in diff.values())} of {len(floats)} tensors differ")


if __name__ == "__main__":
    main(*sys.argv[1:3])
