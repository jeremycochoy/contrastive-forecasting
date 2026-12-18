"""Write results/palette_opening.txt: the 2 new hues of the score figures of the opening against the other series
hues of the 3 scripts, in OKLab Delta E x 100 (the functions linear and oklab of palette_w4096.py).

Part 2: the hue of the Timestral run with no convolution in each column of plots/scores_p32.png against the other
hues of the column: our runs, the black line of the conv3 run and the 2 band tints. Then 2 pale hues of
plots/scores_l_align.png (opacity 0.35 on white):
- the second stage with no L_rep against the window-32,768 run with no L_rep
- phase 2 of the EMA-fixed width-192 run against the window-32,768 run at patch 16

Part 3: the hues of 3 runs of 2026-12-17 (the window-32,768 runs at patch 16 and at width 256, and the width-256 run
with forecast blocks of up to 1,024 values) against the other series hues of the 3 scripts and the 2 band tints.

Part 4: the hue of the 8 + 8-layer window-32,768 run (2026-12-17) against the other series hues of the 5 figures that
show the run.

Part 5: the hue of the patch-32 run with forecast blocks of up to 1,024 values (2026-12-18). First the preview hue
#5e3c99, then the hue of the figures (FB32_HUE of plot_scores_p32.py), each against the hues of the check of
validate_palette.js (--mode light --pairs all, normal floor 15). These hues are the other run hues of the right column
of plots/scores_p32.png and #0f8b8d. Then the 5 nearest hues of the 5 figures that show the run, as in part 4.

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
STAGE2 = "timestral_w8192_align_cov_rep0_d2z80k"  # the second stage with no L_rep
W32 = "timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k"  # the window-32,768 run with no L_rep
PHASE2 = "timestral_w32768_d192h8_align_cov_rep0_phase2_d2z80k"  # phase 2 of the EMA-fixed width-192 run
P16 = "timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k"  # the window-32,768 run at patch 16
PREVIEW = "#5e3c99"  # the hue of the patch-32 run with forecast blocks of up to 1,024 values in the preview (2026-12-18)


def cvd(a, b):
    return min(PW.delta(a, b, "protan"), PW.delta(a, b, "deutan"))


def pale(hue, alpha):
    """The hue of a line at the opacity alpha on white (the blend of matplotlib, in sRGB)."""
    return "#" + "".join(f"{round(255 - alpha * (255 - int(hue[i:i + 2], 16))):02x}" for i in (1, 3, 5))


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
              f"against the other hues of the column (gray band: {P.GRAY} at opacity 0.10, aqua band: {P.AQUA} at "
              "opacity 0.16).", ""]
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
    stage2, w32 = (next(run[6] for run in L.RUNS if run[0] == r) for r in (STAGE2, W32))
    light = pale(stage2, L.PALE_ALPHA)
    lines += [f"plots/scores_l_align.png: the second stage with no L_rep ({stage2}) at opacity {L.PALE_ALPHA} on white "
              f"is {light}.",
              f"  {light} to {w32} (the window-32,768 run with no L_rep): normal {PW.delta(light, w32):.1f}, "
              f"CVD {cvd(light, w32):.1f}",
              f"  At full opacity, {stage2} to {w32}: normal {PW.delta(stage2, w32):.1f}, CVD {cvd(stage2, w32):.1f}", ""]
    phase2, p16 = (next(run[6] for run in L.RUNS if run[0] == r) for r in (PHASE2, P16))
    light = pale(phase2, L.PALE_ALPHA)
    lines += [f"plots/scores_l_align.png: phase 2 of the EMA-fixed width-192 run ({phase2}) at opacity {L.PALE_ALPHA} "
              f"on white is {light}.",
              f"  {light} to {p16} (the window-32,768 run at patch 16): normal {PW.delta(light, p16):.1f}, "
              f"CVD {cvd(light, p16):.1f}",
              f"  At full opacity, {phase2} to {p16}: normal {PW.delta(phase2, p16):.1f}, CVD {cvd(phase2, p16):.1f}", ""]
    lines += ["Part 3: the hues of 3 runs of 2026-12-17 (the window-32,768 runs at patch 16 and at width 256, and the "
              "width-256 run with forecast blocks of up to 1,024 values) against the other series hues of the 3 scripts "
              "and the 2 band tints (the 5 nearest hues of each).", ""]
    for r in (P.P16, P.W256, P.BLOCK):
        rest = sorted({h.lower() for h in hues} - {r.hue.lower()})
        rows = sorted((PW.delta(r.hue, o), cvd(r.hue, o), o) for o in rest)
        lines.append(f"{r.hue} ({r.name.split(chr(10))[0]}): the smallest normal Delta E is {rows[0][0]:.1f} "
                     f"(to {rows[0][2]}). The smallest CVD Delta E is {min(x[1] for x in rows):.1f}.")
        lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}" for n, c, o in rows[:5]]
        lines.append("")
    lines += ["Part 4: the hue of the 8 + 8-layer window-32,768 run against the other series hues of the 5 figures that "
              "show the run: plots/scores_p32.png, plots/gaps_conv3.png, plots/gaps_noconv.png and plots/block1024_80k.png "
              "(the hues of plot_scores_p32.py and the 2 band tints), and plots/scores_l_align.png (each pale line at "
              f"opacity {L.PALE_ALPHA} on white). The 5 nearest hues, then the smallest CVD Delta E.", ""]
    shown = {h.lower(): "" for h in [r.hue for r in P.W8 + P.W32] + [t.hue for t in (P.TS8, P.C8, P.TS32, P.C32)]
             + [P.GRAY, P.AQUA] + [h for _, _, h in SC.LEVELS] + [L.TIMESTRAL[2]]}
    for run in L.RUNS:
        hue = run[6].lower()
        if run[0] in L.PALE:
            shown[pale(hue, L.PALE_ALPHA)] = f"  (pale {hue}, plots/scores_l_align.png)"
        else:
            shown.setdefault(hue, "")
    shown.pop(P.L8.hue.lower())
    rows = sorted((PW.delta(P.L8.hue, o), cvd(P.L8.hue, o), o) for o in shown)
    worst = min(rows, key=lambda x: x[1])
    lines.append(f"{P.L8.hue} ({P.L8.name.split(chr(10))[0]}): contrast on white {PW.contrast_on_white(P.L8.hue):.2f}. "
                 f"The smallest CVD Delta E is {worst[1]:.1f} (to {worst[2]}).")
    lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}{shown[o]}" for n, c, o in rows[:5]]
    lines.append("")
    lines += ["Part 5: the hue of the patch-32 run with forecast blocks of up to 1,024 values against the other run hues "
              "of the right column of plots/scores_p32.png and #0f8b8d (the check of validate_palette.js, --mode light "
              "--pairs all, normal floor 15), then against the other series hues of the 5 figures that show the run "
              "(as in part 4).", ""]
    column = [r.hue.lower() for r in P.W32 if r is not P.FB32] + [P.TS32.hue.lower()]
    for hue, name in ((PREVIEW, "the preview hue"), (P.FB32.hue, "the hue of the figures")):
        lab = PW.oklab(PW.linear(hue))
        rows = sorted((PW.delta(hue, o), cvd(hue, o), o) for o in column)
        lines.append(f"{hue} ({name}): OKLCH L {lab[0]:.3f}, C {(lab[1] ** 2 + lab[2] ** 2) ** 0.5:.3f}. OKLab Delta E "
                     f"to {PREVIEW}: {PW.delta(hue, PREVIEW):.1f}. In the right column, the smallest normal Delta E is "
                     f"{rows[0][0]:.1f} (to {rows[0][2]}), the smallest CVD Delta E is {min(x[1] for x in rows):.1f} "
                     f"(to {min(rows, key=lambda x: x[1])[2]}).")
        lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}" for n, c, o in rows]
        lines.append("")
    shown.pop(P.FB32.hue.lower())
    shown[P.L8.hue.lower()] = ""
    rows = sorted((PW.delta(P.FB32.hue, o), cvd(P.FB32.hue, o), o) for o in shown)
    worst = min(rows, key=lambda x: x[1])
    lines.append(f"{P.FB32.hue} in the 5 figures: contrast on white {PW.contrast_on_white(P.FB32.hue):.2f}. The smallest "
                 f"CVD Delta E is {worst[1]:.1f} (to {worst[2]}).")
    lines += [f"  {o}  normal {n:5.1f}  CVD {c:5.1f}{shown[o]}" for n, c, o in rows[:5]]
    lines.append("")
    (HERE.parent / "results" / "palette_opening.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
