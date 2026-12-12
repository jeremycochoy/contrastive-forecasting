"""Write results/palette_w4096_weights.txt: the hues of the runs and of the 2 Timestral-5M reference scores of
plots/scores_w4096.png, against each other, in OKLab Delta E x 100 (the deltaE of validate_palette of the dataviz
skill).

    python3 palette_w4096.py   # from reports/2026-12-01_timestral_backbone/scripts/

Normal: unsimulated vision (floor 15). CVD: color vision deficiency, the smaller of protan and deutan, Machado 2009 at
severity 1 (floor 8, or 6 with a second cue: each run has its own marker).
"""
import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_scores_terms as SC  # noqa: E402
import plot_w4096_weights as W  # noqa: E402

MACHADO = {  # the CVD matrices of validate_palette (Machado 2009, severity 1), on linear sRGB
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]}


def linear(hue):
    """The linear sRGB channels of a hex hue."""
    c = [int(hue[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]


def oklab(rgb):
    r, g, b = rgb
    lms = [(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3),
           (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3),
           (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)]
    l, m, s = lms
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def simulate(rgb, kind):
    return [min(1.0, max(0.0, sum(m * v for m, v in zip(row, rgb)))) for row in MACHADO[kind]]


def delta(a, b, kind=None):
    """OKLab Delta E x 100 of 2 hex hues, in normal vision (kind None) or in a simulated CVD."""
    pa, pb = linear(a), linear(b)
    if kind:
        pa, pb = simulate(pa, kind), simulate(pb, kind)
    return 100 * math.dist(oklab(pa), oklab(pb))


def contrast_on_white(hue):
    r, g, b = linear(hue)
    return 1.05 / (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05)


def main():
    hues = [(hue, name.replace("\n", " ")) for _, _, name, hue, _ in W.LINES] + [(h, n) for _, n, h in SC.LEVELS]
    lines = ["The hues of the runs and of the 2 Timestral-5M reference scores of plots/scores_w4096.png, against each "
             "other in OKLab Delta E x 100 (the deltaE of validate_palette of the dataviz skill). Normal: unsimulated "
             "vision (floor 15). CVD: color vision deficiency, the smaller of protan and deutan, Machado 2009 at "
             "severity 1 (floor 6 with a second cue: each run has its own marker).",
             "", "Hues:"]
    for hue, name in hues:
        L, a, b = oklab(linear(hue))
        lines.append(f"{hue} {name:72s} OKLCH L {L:.3f}, C {math.hypot(a, b):.3f}; "
                     f"contrast {contrast_on_white(hue):.1f}:1 against white")
    lines += ["", "All pairs, the closest first (score: the smaller of normal / 15 and CVD / 6):"]
    pairs = []
    for (a, na), (b, nb) in itertools.combinations(hues, 2):
        normal, cvd = delta(a, b), min(delta(a, b, "protan"), delta(a, b, "deutan"))
        pairs.append((min(normal / 15, cvd / 6), f"{a} {b}  normal {normal:5.1f}  CVD {cvd:5.1f}  ({na} / {nb})"))
    lines += [text for _, text in sorted(pairs)]
    (HERE.parent / "results" / "palette_w4096_weights.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
