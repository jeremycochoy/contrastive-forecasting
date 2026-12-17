"""Write results/palette_opening.txt: the 2 new hues of the score figures of the opening against the other series
hues of the 3 scripts, in OKLab Delta E x 100 (the functions linear and oklab of palette_w4096.py).

Part 2: the hue of the Timestral run with no convolution in each column of plots/scores_p32.png against the other
hues of the column: our runs, the black line of the conv3 run and the 2 band tints.

    python3 palette_opening.py   # from reports/2026-12-01_timestral_backbone/scripts/

The 3 scripts: plot_scores_p32.py, plot_scores_stage2_w8192.py and plot_scores_l_align.py. The 2 new hues:
the EMA-fixed width-192 run and the 8 + 8-layer run at patch 32. Normal: unsimulated vision (floor 15). CVD: color
vision deficiency, the smaller of protan and deutan, Machado 2009 at severity 1.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import palette_w4096 as PW  # noqa: E402
import plot_scores_l_align as L  # noqa: E402
import plot_scores_p32 as P  # noqa: E402
import plot_scores_stage2_w8192 as S  # noqa: E402
import plot_scores_terms as SC  # noqa: E402

FIXED = "timestral_w8192_d192h8_align_cov_rep0_scratch_d2z80k"
P32 = "timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k"


def cvd(a, b):
    return min(PW.delta(a, b, "protan"), PW.delta(a, b, "deutan"))


def main():
    new = {next(h for r, _, h, _, _ in S.OURS if r == FIXED): "the EMA-fixed width-192 run",
           next(r.hue for r in P.W8 if r.run == P32): "the 8 + 8-layer run at patch 32"}
    hues = ([r.hue for r in P.W8 + P.W32] + [P.GRAY, P.AQUA]
            + [h for _, _, h, _, _ in S.OURS] + [h for _, _, h, _ in S.TIMESTRAL] + [S.P2_HUE]
            + [run[6] for run in L.RUNS] + [L.TIMESTRAL[2]] + [h for _, _, h in SC.LEVELS])
    others = sorted({h.lower() for h in hues} - set(new))
    lines = [__doc__.split("\n\n")[0].replace("\n", " "), "",
             f"The {len(others)} other series hues: {', '.join(others)}", ""]
    for hue, name in new.items():
        rows = sorted((PW.delta(hue, o), cvd(hue, o), o) for o in others)
        lines.append(f"{hue} ({name}): the smallest normal Delta E is {rows[0][0]:.1f} (to {rows[0][2]}, "
                     f"CVD {rows[0][1]:.1f}). The smallest CVD Delta E is {min(r[1] for r in rows):.1f}.")
        lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}" for n, c, o in rows]
        lines.append("")
    a, b = list(new)
    lines += [f"{a} to {b}: normal {PW.delta(a, b):.1f}, CVD {cvd(a, b):.1f}", "",
              "Part 2: the hue of the Timestral run with no convolution in each column of plots/scores_p32.png "
              "against the other hues of the column (gray band: ink at opacity 0.10, aqua band: opacity 0.16).", ""]
    name = lambda t: t.stem.removeprefix("timestral_").removesuffix("_terms")
    for title, runs, (ts, *rest), _ in P.COLUMNS:
        column = {r.hue.lower(): r.name.split("\n")[0] for r in runs}
        column.update({t.hue.lower(): f"the line of {name(t)}" for t in rest})
        gray = P.GRAY.lower()
        column[gray] = f"{column[gray]} and the gray band" if gray in column else "the gray band"
        column[P.AQUA.lower()] = "the aqua band"
        lines.append(f"{ts.hue} ({name(ts)}, {title}):")
        lines += [f"  {o}  normal {PW.delta(ts.hue, o):5.1f}  CVD {cvd(ts.hue, o):5.1f}  {label}"
                  for o, label in sorted(column.items(), key=lambda item: PW.delta(ts.hue, item[0]))]
        lines.append("")
    (HERE.parent / "results" / "palette_opening.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
