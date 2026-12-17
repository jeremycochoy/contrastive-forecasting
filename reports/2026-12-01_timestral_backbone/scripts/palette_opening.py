"""Write results/palette_opening.txt: the 2 new hues of the score figures of the opening against the other series
hues of the 3 scripts, in OKLab Delta E x 100 (the functions linear and oklab of palette_w4096.py).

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
        rows = sorted((PW.delta(hue, o), min(PW.delta(hue, o, "protan"), PW.delta(hue, o, "deutan")), o)
                      for o in others)
        lines.append(f"{hue} ({name}): the smallest normal Delta E is {rows[0][0]:.1f} (to {rows[0][2]}, "
                     f"CVD {rows[0][1]:.1f}). The smallest CVD Delta E is {min(r[1] for r in rows):.1f}.")
        lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}" for n, c, o in rows]
        lines.append("")
    a, b = list(new)
    lines.append(f"{a} to {b}: normal {PW.delta(a, b):.1f}, "
                 f"CVD {min(PW.delta(a, b, 'protan'), PW.delta(a, b, 'deutan')):.1f}")
    (HERE.parent / "results" / "palette_opening.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
