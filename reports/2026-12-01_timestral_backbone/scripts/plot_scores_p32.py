"""GM-MASE and GM-CRPS of our 11 EMA-ramp runs with the Timestral decode against the 2 Timestral runs of the same
window, and their tables.

    python3 plot_scores_p32.py   # from reports/2026-12-01_timestral_backbone/scripts/

Writes plots/scores_p32.png and prints the tables `patch32_runs`, `w32768_patch16_width256` and
`w32768_patch32_block1024` of details.json.

The 11 runs train from scratch with the EMA ramp 0.99995 to 1, D2Z over 80,000 steps and the rows of the Timestral
run of the same window. 8 runs have width 192 with 8 heads of 24, and 3 runs have width 256 with 8 heads of 32. The 5 runs of code c74fa6a4 (the rules of Timestral
for the values that are not observed, --late-queries off): the 3 patch-32 runs (--patch 32), the 8 + 8-layer window-8,192
run with --patch 16, and the 8 + 8-layer window-32,768 run. The 2 EMA-ramp runs of code 3c5e53e4 (patch 16, 6 + 6 layers, our rules: forward-filled values are
real values, each leading 0 is padding): no L_rep, and L_rep 1 with the positive pair removed. Each score: B4 with
the Timestral decode (score.py of 8090b8a0, --decode timestral), from results/<run>/scores.csv. The 2 EMA-ramp
runs also have B4 with our decode (the rows b4 and b4_c1024, their official scores): plots/scores_stage2_w8192.png.
The 2 runs of 2026-12-17 at window 32,768 (results/<run>/start_record.txt): the FLAGS of the window-32,768 run with no
L_rep with one change each, --patch 16 (code 8090b8a0) or --width 256 (8 heads of 32, code e2c14843: the fused
attention kernel for 8 heads of 24 also takes the head size 32, and the score.py of e2c14843 is that of 8090b8a0).
The third run of 2026-12-17 at window 32,768: the FLAGS of the run at patch 16 with --width 256 and --forecast-block 64
(code e2c14843). Its forecast blocks in training have 1 to 64 patches of 16 values, thus up to 1,024 values. With no
--forecast-block, the longest block is 1/8 of the window (FORECAST_PART of train.py): 1,024 values at window 8,192 and
4,096 values at window 32,768. The Timestral runs: blocks of up to 32 patches of 32 values, thus 1,024 values
(block_size and patch_size of results/timestral_moirai_cov8h_d2z*_config.json).
The 8 + 8-layer window-32,768 run (2026-12-17): the FLAGS of the 8 + 8-layer window-8,192 run at patch 16 with --window
32768 --batch-size 64 --forecast-block 64 (code c74fa6a4, the score.py of 8090b8a0, results/<run>/start_record.txt).
Its forecast blocks also have up to 1,024 values.
The patch-32 run with forecast blocks of up to 1,024 values (2026-12-18): the FLAGS of the width-256 run with forecast
blocks of up to 1,024 values, with --patch 32 --forecast-block 32 in place of --patch 16 --forecast-block 64 (code
e2c14843, results/<run>/start_record.txt). These are also the FLAGS of the window-32,768 run at width 256 with
--forecast-block 32. Its forecast blocks have 1 to 32 patches of 32 values, thus up to 1,024 values.

The figure: all 97 configurations at the context of 8,192 values, the only context of the Timestral scores
(results/timestral_moirai_cov8h_d2z*_terms.csv). The decode labels: ts for the 4 runs at window 8,192,
ts_c8192 for the 7 runs at window 32,768. Left column: window 8,192, against moirai_cov8h_d2z and
moirai_cov8h_d2z_conv3. Right column: window 32,768, against moirai_cov8h_d2z_32k and
moirai_cov8h_d2z_32k_conv3. The conv3 runs: the commands of the 2 runs with no convolution plus --depthwise-conv 3
(results/timestral_conv3_commands.txt). Each Timestral line has its own band of one noise threshold: gray for the
run with no convolution, aqua for the conv3 run. Open markers at 10k: the 10k head of the same run with our decode
(--decode ours, folder eval/10k/ours_c8192_8090b8a0, the last lines of score.log). The y range of each panel comes
from the filled points and the bands. An open marker with a value above this range is on the top edge, with the value
as a label.
The x axis stops at the last scored stop. At each stop, the 2 stars have their own x positions (SHIFT). The 5-point
star of the width-256 run with forecast blocks of up to 1,024 values is 1.5k to the left of the stop. The 4-point star
of the 8 + 8-layer window-32,768 run is 1.5k to the right of the stop. Thus you can see both stars. The other points
stay at their stop (also the X of the patch-32 run with forecast blocks of up to 1,024 values).
The first line of each legend name of our runs gives the code name of the run (CODES, terms.code_names of
details.json). TAG follows the code name for a run at window 32,768 with no --forecast-block (legend_name).
plot_gaps.py uses the same names.
"""
import re
from collections import namedtuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402

import plot_scores_terms as SC  # noqa: E402

EXP = SC.EXP
RES = EXP / "results"
OUT = EXP / "plots" / "scores_p32.png"
Run = namedtuple("Run", "run name decode hue marker")
# The hues: slots 2, 7 and 8 of the palette of the dataviz skill (validate_palette.js: PASS on the hard checks), and
# #22bbff for the 8 + 8-layer run at patch 32: the smallest OKLab Delta E to the other series hues of the 3 score
# figures of the opening is in results/palette_opening.txt (scripts/palette_opening.py).
# The 2 EMA-ramp runs keep the hues and markers of plots/scores_stage2_w8192.png and plots/scores_l_align.png:
# navy (outside the lightness band of the validator, far from #22bbff in lightness) and olive (slot 8 and olive: a CVD
# WARN, deutan 6.9). Thus each run of the left column also has its own marker.
TS_RULES = "the rules of Timestral for the values that are not observed"
# The rules of code 3c5e53e4 (rows 6 and 7 of results/timestral_differences_2026-12-16.md), at the start of the 2 runs
# of this code (2026-12-16 11:34:10 UTC, results/<run>/start_record.txt).
OUR_RULES = "our rules: forward-filled values are real values, each leading 0 is padding"
# The parameters, backbone + head, by (patch, layers, width): the backbone from the model line of each
# start_record.txt (train.py counts no teacher_ parameter), the head from line 1 of each head log
# (results/<run>/logs_*/head_<k>k.log).
PARAMS = {(16, 6, 192): "6,495,819 + 4,196,320", (16, 8, 192): "8,601,099 + 4,196,320",
          (32, 6, 192): "6,526,539 + 4,691,584", (32, 8, 192): "8,631,819 + 4,691,584",
          (32, 6, 256): "11,572,299 + 5,964,864", (16, 6, 256): "11,531,339 + 5,448,096"}
HEADS = {192: "8 heads of 24", 256: "8 heads of 32"}  # --heads 8 (the FLAGS of results/<run>/run_folder/run.env)


# The code names of the user (2026-12-18), the table of terms.code_names of details.json. The other runs and the
# Timestral runs have no code name.
CODES = {"timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k": "[Red]",
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k": "[Brown]",
         "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k": "[Navy]",
         "timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k": "[Light blue]",
         "timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k": "[Run 1]",
         "timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k": "[Violet]",
         "timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k": "[A]",
         "timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k": "[B]",
         "timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k": "[C]",
         "timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k": "[R32]",
         "timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k": "[D]"}
# The tag of the user (2026-12-18) for a run at window 32,768 with no --forecast-block: its forecast blocks in training
# have up to 4,096 values (1/8 of the window, FORECAST_PART of train.py).
TAG = "(incorrect 4k forecast blocks)"


def tag(run):
    """TAG for a run at window 32,768 with no --forecast-block in the FLAGS of results/<run>/run_folder/run.env, else
    None."""
    env = RES / run / "run_folder" / "run.env"
    if not env.exists():  # each run with no run folder trains at a window under 32,768
        assert "w32768" not in run, run
        return None
    flags = re.search(r'^FLAGS="([^"]*)"', env.read_text(), re.M).group(1).split()
    return TAG if flags[flags.index("--window") + 1] == "32768" and "--forecast-block" not in flags else None


def legend_name(run, name, sep="\n"):
    r"""The legend name of a run: its code name and its tag (if any), then the name. sep "\n": the code name and the
    tag on their own first line. sep " ": in front of the first line of the name."""
    head = " ".join(p for p in (CODES.get(run), tag(run)) if p)
    return f"{head}{sep}{name}" if head else name


def our_name(loss, patch, layers, second=None, width=192):
    """The legend name of one of our runs: the facts that differ between our lines. The second line (second): the
    rules for the values that are not observed, or the forecast blocks."""
    name = (f"{loss} · patch {patch} · {layers} + {layers} layers · width {width}, {HEADS[width]} · "
            f"{PARAMS[patch, layers, width]} parameters")
    return f"{name}\n{second}" if second else name


REP1C, REP0 = "L_align, L_rep 1, positive pair removed", "L_align, no L_rep"
# The 2 runs of 2026-12-17 (patch 16, width 256): 2 hues that no other series of the 3 score figures of the opening uses.
# validate_palette.js of the dataviz skill on the 4 run hues and the hue of moirai_cov8h_d2z_32k (--mode light --pairs
# all): PASS on the lightness band, the CVD separation (worst 9.7) and the normal-vision floor (worst 16.5). FAIL on the
# chroma floor of #0f8b8d (the old hue of moirai_cov8h_d2z_32k, a dashed line). Contrast WARN of #f47230 and #e060e8:
# the legend names each line. The Delta E to the other hues: results/palette_opening.txt (scripts/palette_opening.py).
# The run with forecast blocks of up to 1,024 values (2026-12-17): plum, a hue that no other series of the 3 score
# figures uses, and the star marker. validate_palette.js on the 5 run hues and #0f8b8d (--mode light --pairs all): the
# same results as above. Its nearest hue in the 3 scripts: #c2187a (normal 11.8, CVD 9.0). Its smallest CVD Delta E:
# 3.3, to the gray #555555 of plots/scores_l_align.png (thin, square markers). palette_opening.txt, part 3.
BLOCK_HUE = "#8d0765"
BLOCK_LINE = "forecast blocks of up to 1,024 values (--forecast-block 64)"
# The 8 + 8-layer window-32,768 run (2026-12-17): gold (#ccb501) and the 4-point star (4, 1, 0), a hue and a marker that
# no other run of the report uses. validate_palette.js on the 6 run hues of the right column and #0f8b8d (--mode light
# --pairs all): PASS on the lightness band and the normal-vision floor (worst 16.5). CVD WARN: #ccb501 to #f47230, 6.9
# (the 2 runs have different markers). FAIL on the chroma floor of #0f8b8d, as above. Contrast WARN of #f47230, #e060e8
# and #ccb501: the legend names each line. Its nearest hues in the 3 scripts: results/palette_opening.txt, part 4.
L8_HUE, L8_MARKER = "#ccb501", (4, 1, 0)
L8_LINE = "forecast blocks of up to 1,024 values (--forecast-block 64)"
# The patch-32 run with forecast blocks of up to 1,024 values (2026-12-18): #4e4488 and the marker X. The preview hue
# #5e3c99 fails the normal-vision floor of validate_palette.js on the 7 run hues of the right column and #0f8b8d
# (--mode light --pairs all). Its normal Delta E is 12.1 to #6a4ce2 and 13.7 to #8d0765. #4e4488 is the nearest hue to
# #5e3c99 (OKLab Delta E 4.4) that passes this check: the normal-vision floor (worst 15.0, to #6a4ce2), the lightness
# band and the chroma floor (L 0.431, C 0.109). Its smallest CVD Delta E in the right column: 7.8, to #8d0765 (the
# star). The other results stay those above: the CVD WARN of #ccb501 to #f47230 (6.9), the chroma FAIL of #0f8b8d, the
# contrast WARN.
# results/palette_opening.txt, part 5.
FB32_HUE, FB32_MARKER = "#4e4488", "X"
FB32_LINE = "forecast blocks of up to 1,024 values (--forecast-block 32)"
W32 = [Run("timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k",
           our_name(REP0, 32, 6), "ts_c8192", "#f47230", "P"),
       Run("timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k",
           our_name(REP1C, 32, 6), "ts_c8192", "#6a4ce2", "h"),
       Run("timestral_w32768_d192h8_align_cov_rep0_p16_scratch_emaramp_b64_d2z80k",
           our_name(REP0, 16, 6), "ts_c8192", "#006820", "s"),
       Run("timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k",
           our_name(REP0, 32, 6, width=256), "ts_c8192", "#e060e8", "D"),
       Run("timestral_w32768_d256h8_align_cov_rep0_p16_scratch_emaramp_b64_fb64_d2z80k",
           our_name(REP0, 16, 6, BLOCK_LINE, width=256), "ts_c8192", BLOCK_HUE, "*"),
       Run("timestral_w32768_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_b64_fb64_d2z80k",
           our_name(REP1C, 16, 8, L8_LINE), "ts_c8192", L8_HUE, L8_MARKER),
       Run("timestral_w32768_d256h8_align_cov_rep0_p32_scratch_emaramp_b64_fb32_d2z80k",
           our_name(REP0, 32, 6, FB32_LINE, width=256), "ts_c8192", FB32_HUE, FB32_MARKER)]
P16, W256, BLOCK, L8, FB32 = W32[2], W32[3], W32[4], W32[5], W32[6]
# At 10k, the 2 stars are 0.0060 GM-CRPS apart in plots/gaps_conv3.png (0.0048 in plots/scores_l_align.png). In
# plots/scores_p32.png, the 5-point star has the GM-MASE of moirai_cov8h_d2z_32k_conv3 (0.8493), and the 4-point star is
# 0.0001 GM-CRPS from moirai_cov8h_d2z_32k. At 40k, the 2 stars are 0.0016 GM-CRPS apart in plots/gaps_conv3.png (0.0022
# in plots/scores_l_align.png). At 80k, they are 0.0035 GM-CRPS apart in plots/gaps_conv3.png (0.0015 in
# plots/scores_l_align.png). At the same x, the 4-point star covers the 5-point star. The shift of each star from its
# stop, in k (the other points: no shift).
SHIFT = {BLOCK.run: -1.5, L8.run: 1.5}


def xs(run, stops):
    """The x positions of the points of a run: the stop plus the SHIFT of the run."""
    return [k + SHIFT.get(run, 0) for k in stops]


W8 = [Run("timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k",
          our_name(REP1C, 16, 8, TS_RULES), "ts", "#ec4647", "s"),
      Run("timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
          our_name(REP1C, 16, 6, OUR_RULES), "ts", "#8a7a00", "h"),
      Run("timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
          our_name(REP0, 16, 6, OUR_RULES), "ts", "#1b2a8a", "P"),
      Run("timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k",
          our_name(REP1C, 32, 8, TS_RULES), "ts", "#22bbff", "o")]
# The EMA-ramp run of the same loss at patch 16 and window 8,192 (B4 with our decode): the base of each run.
BASES = {"timestral_w32768_d192h8_align_cov_rep0_p32_scratch_emaramp_b64_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep0_scratch_emaramp_d2z80k",
         "timestral_w32768_d192h8_align_cov_rep1c_p32_scratch_emaramp_b64_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
         "timestral_w8192_d192h8_l8_align_cov_rep1c_p32_scratch_emaramp_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k",
         "timestral_w8192_d192h8_l8_align_cov_rep1c_p16_scratch_emaramp_d2z80k":
         "timestral_w8192_d192h8_align_cov_rep1c_scratch_emaramp_d2z80k"}
# The Timestral runs (value space, 8 layers): the run with no convolution (dashed, gray band, its hue of
# plots/scores_stage2_w8192.png) and its conv3 run, the same command plus --depthwise-conv 3 (dotted, black, aqua band:
# slot 3 of the palette, no run of this figure has it). The OKLab Delta E of the 2 hues of the runs with no convolution
# to the other hues of their column: results/palette_opening.txt.
Timestral = namedtuple("Timestral", "stem name marker line tint alpha band hue")
BAND = ("± noise threshold: the largest score gap between 2 seeds\n"
        "of our width-320 backbone at the stops 50k to 166k")
NO_CONV, CONV3 = (0, (4, 2)), (0, (1, 1.6))
GRAY, AQUA = SC.INK, "#00b894"
# The parameters of a Timestral run (the full model): 5,208,960 with no convolution (the Model entry of
# timestral-reproduction-25, results/timestral_moirai_cov8h_d2z_model.txt line 4), 5,213,568 with --depthwise-conv 3
# (results/timestral_conv3_commands.txt lines 7 and 22).
TS_PARAMS = {"none": "5,208,960", "conv3": "5,213,568"}
TS8 = Timestral("timestral_moirai_cov8h_d2z_terms",
                f"Timestral moirai_cov8h_d2z · no convolution · {TS_PARAMS['none']} parameters", "D", NO_CONV, GRAY, 0.10,
                f"moirai_cov8h_d2z {BAND}", "#8c564b")
C8 = Timestral("timestral_moirai_cov8h_d2z_conv3_terms",
               f"Timestral moirai_cov8h_d2z_conv3 · convolution of kernel 3 · {TS_PARAMS['conv3']} parameters", "v", CONV3,
               AQUA, 0.16, "moirai_cov8h_d2z_conv3 ± noise threshold", SC.INK)
TS32 = Timestral("timestral_moirai_cov8h_d2z_32k_terms",
                 f"Timestral moirai_cov8h_d2z_32k · no convolution · {TS_PARAMS['none']} parameters", "^", NO_CONV, GRAY, 0.10,
                 f"moirai_cov8h_d2z_32k {BAND}", "#0f8b8d")
C32 = Timestral("timestral_moirai_cov8h_d2z_32k_conv3_terms",
                f"Timestral moirai_cov8h_d2z_32k_conv3 · convolution of kernel 3 · {TS_PARAMS['conv3']} parameters", "v", CONV3,
                AQUA, 0.16, "moirai_cov8h_d2z_32k_conv3 ± noise threshold", SC.INK)
COLUMNS = [  # (title, our runs, the 2 Timestral runs, the legend title)
    ("runs trained on windows of 8,192 values · batch 256", W8, (TS8, C8),
     "Runs trained on windows of 8,192 values · batch 256 · rows 212 real (covariates) / 8 ARMA / 16 composite / 20 crossfade"),
    ("runs trained on windows of 32,768 values · batch 64", W32, (TS32, C32),
     f"Runs trained on windows of 32,768 values · batch 64 · rows 53 real (covariates) / 2 ARMA / 4 composite / 5 crossfade\n{TS_RULES}"),
]


def shared(ts_params="parameters"):
    """The text under a figure: the facts that all our runs share, then the facts that all the Timestral runs share.
    Sources: results/<run>/start_record.txt and run_folder/run.env (the teacher ramp, the rate, the head), rows 3 to 7,
    12 and 13 of results/timestral_differences_2026-12-16.md (the layers, the convolution, the random sign flip, the
    rules for the values that are not observed, the head and the teacher), train.py of c74fa6a4 lines 41 and 42 (the
    blocks of Timestral), results/timestral_moirai_cov8h_d2z_config.json (patch_size 32, 8 blocks, d_model 192,
    block_size 32: the forecast blocks), FORECAST_PART of train.py (the default forecast block of our runs),
    score.py of 8090b8a0 lines 263 to 273 (the quantile cap: cap_forecasts, scale * k), 364 and 365 (the Timestral
    decode)."""
    return ("Our runs: Timestral layers in 2 stacks (encoder + forecaster) · "
            "from scratch · "
            "rate: 10k warmup to 1e-3, then linear to 0 at 80k (D2Z) · random sign flip of each row at each step\n"
            "Forecast blocks in training: our runs, up to 1/8 of the window (1,024 values at window 8,192, 4,096 values "
            "at window 32,768) if the name gives no other limit · the Timestral runs, up to 1,024 values\n"
            "Teacher of our runs: an EMA teacher with the EMA ramp (the momentum increases linearly from 0.99995 to 1 "
            "over the run)\n"
            "Convolution: our runs have the depthwise causal convolution of kernel 3 before the time attention of each "
            "layer, the same as the 2 Timestral runs with convolution\n"
            "Parameters of our runs: backbone + head · the head trains after the backbone (D2Z 15k)\n"
            "Timestral runs: value space · no teacher, thus no EMA · 1 stack of 8 layers · patch 32 · width 192, 8 heads of 24 · "
            f"{ts_params}: the full model (the head trains with the backbone) ·\n"
            f"{TS_RULES}: each missing value and the left padding are not observed (no forward fill), each leading 0 is a "
            "value\n"
            "B4 score, Timestral decode: mirror average (the mean of the forecast of the context and the negated forecast "
            "of the negated context), clamp at 0 (for a context with no negative value),\n"
            "quantile cap (each quantile within the observed range ± 10,000 times the normalizer scale), full context per "
            "pass\n"
            "value space: the model forecasts the values · positive pair removed: the positive cosine of L_rep is the "
            "constant 1, with no gradient, thus L_rep pushes the negatives only")
OPEN = "open marker: the 10k head of the same run, B4 score with our decode"
SIZE = {"*": 13, L8_MARKER: 14}  # the 2 stars have a smaller area than the other markers at the same size
FIG_WIDTH = 17.5  # inches: the left legend names (width and heads included) end before the right legend
STOPS = (10, 20, 40, 60, 80)  # the planned stops (k) of the EMA-ramp runs


def ORDER(r, i):
    """The zorder of a run: the first run on top, but the 8 + 8-layer window-32,768 run above all. At each stop, the
    2 stars have their own x positions (SHIFT)."""
    return 3.15 if r is L8 else 3.1 - 0.05 * i


def joined(stops):
    """The line style of a run: "none" (markers only) if a planned stop between its scored stops has no score."""
    inside = [k for k in STOPS if min(stops) < k < max(stops)]
    return "-" if all(k in stops for k in inside) else "none"


def text_under(fig, top, text):
    """Write the text under the panels (from the height top, a figure fraction). Return the height of its lower edge."""
    t = fig.text(0.01, top - 0.005, text, ha="left", va="top", color=SC.INK, fontsize=8.6)
    fig.canvas.draw()
    return t.get_window_extent().transformed(fig.transFigure.inverted()).y0
NOISE = SC.NOISE


def ours(run, decode):
    """{stop_k: (GM-MASE, GM-CRPS)} of one decode label of one of our runs."""
    s = pd.read_csv(RES / run / "scores.csv", dtype={"score_sha": str})
    s = s[s.decode == decode]
    return {int(k): (m, c) for k, m, c in zip(s.stop_k, s.gm_mase, s.gm_crps)}


def timestral(stem):
    """{stop_k: (GM-MASE, GM-CRPS)} of a Timestral run, all 97 configurations, context 8,192."""
    s = pd.read_csv(RES / f"{stem}.csv")
    s = s[s.term == "all"]
    return {int(k): (m, c) for k, m, c in zip(s.stop_k, s.gm_mase, s.gm_crps)}


def our_decode(run):
    """(GM-MASE, GM-CRPS) of the 10k head with --decode ours at the context 8,192, or None."""
    log = RES / run / "eval" / "10k" / "ours_c8192_8090b8a0" / "score.log"
    if not log.exists():
        return None
    text = log.read_text()
    return tuple(float(re.search(rf"^GM-{m} \(97 configs\): ([0-9.]+)", text, re.M).group(1)) for m in ("MASE", "CRPS"))


def last_stop():
    return max(k for col in COLUMNS for r in col[1] for k in ours(r.run, r.decode))


def panel(ax, m, runs, tss, last):
    SC.style(ax)
    x, shown = [], []  # shown: the filled points and the band edges, which set the y range
    for ts in tss:
        t = {k: v for k, v in timestral(ts.stem).items() if k <= last}
        x = sorted(t)
        y = [t[k][m] for k in x]
        noise = NOISE[("mase", "crps")[m]]
        shown += [v - noise for v in y] + [v + noise for v in y]
        ax.fill_between(x, [v - noise for v in y], [v + noise for v in y], color=ts.tint, alpha=ts.alpha,
                        linewidth=0, label=ts.band, zorder=0)
        ax.plot(x, y, color=ts.hue, marker=ts.marker, markersize=7, linewidth=1.4, linestyle=ts.line, label=ts.name,
                zorder=2)
    for i, r in enumerate(runs):  # the first run on top: at 10k, the 2 runs at window 32,768 overlap
        s = ours(r.run, r.decode)
        shown += [s[k][m] for k in s]
        ax.plot(xs(r.run, sorted(s)), [s[k][m] for k in sorted(s)], color=r.hue, marker=r.marker, markersize=SIZE.get(r.marker, 8.5),
                linewidth=2.2, linestyle=joined(s), label=legend_name(r.run, r.name), zorder=ORDER(r, i))
    pad = (max(shown) - min(shown)) * 0.06
    top = max(shown) + pad
    ax.set_ylim(min(shown) - pad, top)
    handles = []
    for r in runs:
        test = our_decode(r.run)
        if test:  # above the y range: the open marker on the top edge, its value as a label
            y = min(test[m], top)
            ax.plot([10, 10], [ours(r.run, r.decode)[10][m], y], color=r.hue, linewidth=0.9, zorder=2.8)
            handles.append(ax.plot([10], [y], color=r.hue, marker=r.marker, markersize=8.5, markerfacecolor="white",
                                   markeredgewidth=1.5, linestyle="none", clip_on=False, zorder=3.2)[0])
            if test[m] > top:
                ax.annotate(f"{test[m]:.4f}", (10, top), xytext=(9, -3), textcoords="offset points", va="center",
                            color=r.hue, fontsize=8.5, annotation_clip=False)
    stops = sorted({k for r in runs for k in ours(r.run, r.decode)} | set(x))
    ax.set_xticks(stops, [f"{k}k" for k in stops], fontsize=8.5)
    ax.set_xlim(stops[0] - 4, stops[-1] + 4)
    return handles


def table():
    """The markdown of the table `patch32_runs` of details.json."""
    runs = W8 + W32
    refs = {t: timestral(t.stem) for t in (TS8, C8, TS32, C32)}
    pair = lambda v: f"{v[0]:.4f} / {v[1]:.4f}" if v else "n/a"
    diff = lambda a, b: (f"{a[0] - b[0]:+.4f} / {a[1] - b[1]:+.4f}".replace("-", "\u2212")) if a and b else "n/a"
    full = {r.run: ("ts", "32,768" if r in W32 else "8,192") for r in runs}
    names = {W8[0].run: "8 + 8 layers, patch 16, window 8,192", W8[1].run: "EMA-ramp run with L_rep 1 (6 + 6 layers, patch 16, window 8,192)",
             W8[2].run: "EMA-ramp run with no L_rep (6 + 6 layers, patch 16, window 8,192)", W8[3].run: "8 + 8 layers, patch 32, window 8,192",
             W32[0].run: "No L_rep, window 32,768", W32[1].run: "L_rep 1, window 32,768",
             P16.run: "No L_rep, window 32,768, patch 16", W256.run: "No L_rep, window 32,768, width 256",
             BLOCK.run: "No L_rep, window 32,768, patch 16, width 256, forecast blocks of up to 1,024 values",
             L8.run: "L_rep 1, window 32,768, patch 16, 8 + 8 layers, forecast blocks of up to 1,024 values",
             FB32.run: "No L_rep, window 32,768, patch 32, width 256, forecast blocks of up to 1,024 values"}
    rows = ["| Stop | Context | " + " | ".join(names[r.run] for r in runs) + " | moirai_cov8h_d2z | moirai_cov8h_d2z_conv3 "
            "| moirai_cov8h_d2z_32k | moirai_cov8h_d2z_32k_conv3 |",
            "|" + "---|" * (len(runs) + 6)]
    stops = sorted({k for r in runs for k in ours(r.run, "ts")})
    for k in stops:
        for context, labels in (("32,768", {"ts"}), ("8,192", {"ts_c8192", "ts"}), ("1,024", {"ts_c1024"})):
            cells = []
            for r in runs:
                got = [d for d in labels if (d != "ts" or full[r.run][1] == context) and k in ours(r.run, d)]
                cells.append(pair(ours(r.run, got[0])[k]) if got else "n/a")
            if set(cells) == {"n/a"}:
                continue
            ts_cells = [pair(refs[t].get(k)) if context == "8,192" else "n/a" for t in (TS8, C8, TS32, C32)]
            rows.append(f"| {k}k | {context} | " + " | ".join(cells + ts_cells) + " |")
    rows += ["", "Each run minus the 2 Timestral runs of its window at the same step, context 8,192:", "",
             "| Stop | Run | Minus moirai_cov8h_d2z or moirai_cov8h_d2z_32k (no convolution) "
             "| Minus moirai_cov8h_d2z_conv3 or moirai_cov8h_d2z_32k_conv3 (convolution of kernel 3) |",
             "|---|---|---|---|"]
    for k in stops:
        for r in runs:
            own = ours(r.run, r.decode).get(k)
            if own:
                no_conv, conv3 = (TS8, C8) if r in W8 else (TS32, C32)
                rows.append(f"| {k}k | {names[r.run]} | {diff(own, refs[no_conv].get(k))} "
                            f"| {diff(own, refs[conv3].get(k))} |")
    rows += ["", "The 10k heads with our decode (`--decode ours`), context 8,192. The last column: minus the EMA-ramp "
             "run of the same loss at patch 16 and window 8,192 (6 + 6 layers, our decode, 10k):", "",
             "| Run | Our decode | Timestral decode | Our decode minus Timestral decode "
             "| Our decode minus the EMA-ramp run of the same loss |", "|---|---|---|---|---|"]
    for r in runs:
        test = our_decode(r.run)
        if test:
            ts10, base10 = ours(r.run, r.decode)[10], ours(BASES[r.run], "b4")[10]
            rows.append(f"| {', '.join(r.name.split(chr(10))[0].split(' · ')[:-1])}, "  # no parameters
                        f"{'window 32,768' if r in W32 else 'window 8,192'} | {pair(test)} | {pair(ts10)} | "
                        f"{diff(test, ts10)} | {diff(test, base10)} |")
    return "\n".join(rows)


def table_one_change():
    """The markdown of the table `w32768_patch16_width256` of details.json: the window-32,768 runs at patch 16, at
    width 256 and with forecast blocks of up to 1,024 values against the window-32,768 run with no L_rep (the base:
    patch 32, width 192), at each stop of the runs at patch 16 and at width 256, at the 3 contexts (the labels ts,
    ts_c8192 and ts_c1024 of each scores.csv). n/a: a stop with no score yet."""
    base = W32[0]
    pair = lambda v: f"{v[0]:.4f} / {v[1]:.4f}" if v else "n/a"
    diff = lambda a, b: f"{a[0] - b[0]:+.4f} / {a[1] - b[1]:+.4f}".replace("-", "\u2212") if a and b else "n/a"
    rows = ["| Stop | Context | No L_rep, window 32,768 (patch 32, width 192) | Patch 16 | Patch 16 minus the base "
            "| Width 256 | Width 256 minus the base | Patch 16, width 256, forecast blocks of up to 1,024 values "
            "| Patch 16, width 256, forecast blocks of up to 1,024 values minus the base |",
            "|---|---|---|---|---|---|---|---|---|"]
    stops = sorted(set(ours(P16.run, "ts")) & set(ours(W256.run, "ts")))
    for k in stops:
        for context, label in (("32,768", "ts"), ("8,192", "ts_c8192"), ("1,024", "ts_c1024")):
            b, p16, w256, block = (ours(r.run, label).get(k) for r in (base, P16, W256, BLOCK))
            rows.append(f"| {k}k | {context} | {pair(b)} | {pair(p16)} | {diff(p16, b)} | {pair(w256)} | "
                        f"{diff(w256, b)} | {pair(block)} | {diff(block, b)} |")
    return "\n".join(rows)


def stop_file_80k(run):
    """{run: (GM-MASE, GM-CRPS)} of the Timestral runs at 80k and the context of 32,768 values: the row 32,768 of the
    first table of results/<run>/stop_80k.md (the Timestral CSV files have the context of 8,192 values only)."""
    lines = [x for x in (RES / run / "stop_80k.md").read_text().splitlines() if x.startswith("| ")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    row = next([c.strip() for c in x.strip("|").split("|")] for x in lines if x.startswith("| 32,768 |"))
    out = {}
    for t in (TS32, C32):
        stem = t.stem.removeprefix("timestral_").removesuffix("_terms")
        i = next(i for i, h in enumerate(head) if f"({stem})" in h)
        out[t.stem] = tuple(float(v) for v in row[i].split(" / "))
    return out


def table_fb32():
    """The markdown of the table `w32768_patch32_block1024` of details.json. It gives the patch-32 run with forecast
    blocks of up to 1,024 values at its 5 stops (the context of 8,192 values, and the context of 32,768 values at 80k).
    It also gives this run minus 7 runs at the same step and context. Bold: a difference beyond its noise threshold.
    n/a: no score of the run at this context."""
    noise = (NOISE["mase"], NOISE["crps"])
    sign = lambda v, t: (f"**{v:+.4f}**" if abs(v) > t else f"{v:+.4f}").replace("-", "\u2212")
    diff = lambda a, b: f"{sign(a[0] - b[0], noise[0])} / {sign(a[1] - b[1], noise[1])}" if a and b else "n/a"
    others = [("Minus the same run at patch 16 (`--forecast-block 64`)", BLOCK), ("Minus the same run with no `--forecast-block`", W256),
              ("Minus the 8 + 8-layer window-32,768 run", L8), ("Minus the 8 + 8-layer window-8,192 run at patch 16", W8[0]),
              ("Minus the 8 + 8-layer window-8,192 run at patch 32", W8[3]),
              ("Minus moirai_cov8h_d2z_32k", TS32), ("Minus moirai_cov8h_d2z_32k_conv3", C32)]
    rows = ["| Stop | Context | This run | " + " | ".join(n for n, _ in others) + " |", "|" + "---|" * (len(others) + 3)]
    stops = sorted(ours(FB32.run, "ts_c8192"))
    for k, context in [(k, "8,192") for k in stops] + [(80, "32,768")]:
        own = ours(FB32.run, "ts_c8192" if context == "8,192" else "ts")[k]
        cells = []
        for _, r in others:
            if isinstance(r, Timestral):
                v = timestral(r.stem).get(k) if context == "8,192" else stop_file_80k(FB32.run)[r.stem]
            elif r in W8:
                v = ours(r.run, "ts").get(k) if context == "8,192" else None  # window 8,192: no context of 32,768
            else:
                v = ours(r.run, "ts_c8192" if context == "8,192" else "ts").get(k)
            cells.append(diff(own, v))
        rows.append(f"| {k}k | {context} | {own[0]:.4f} / {own[1]:.4f} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    last = last_stop()
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 11.6))
    fig.suptitle("Our 11 EMA-ramp runs against the 2 Timestral runs of the same training window. All filled points: the "
                 "context of 8,192 values, the Timestral decode, all 97 configurations", x=0.01, ha="left", color=SC.INK, fontsize=12)
    opens = {}
    for c, (title, runs, tss, _) in enumerate(COLUMNS):
        for m, (metric, label) in enumerate(SC.METRICS):
            ax = axes[m, c]
            opens.setdefault(c, panel(ax, m, runs, tss, last))
            ax.set_title(f"{label}, {title}", color=SC.INK, fontsize=10.5, loc="left")
            ax.set_ylabel(f"{label}, lower is better", color=SC.INK2, fontsize=9)
            if m == 1:
                ax.set_xlabel("Step of the D2Z run", color=SC.INK2, fontsize=9)
    top = 0.47  # the panels end above this height (figure fraction)
    fig.tight_layout(rect=(0, top, 1, 0.97))
    below = text_under(fig, top, shared())
    style = dict(loc="upper left", frameon=False, fontsize=8.4, labelcolor=SC.INK, title_fontsize=8.6,
                 alignment="left", handler_map={tuple: HandlerTuple(ndivide=None)})
    for c, (_, runs, tss, legend_title) in enumerate(COLUMNS):
        handles, labels = axes[0, c].get_legend_handles_labels()
        handle = dict(zip(labels, handles))
        names = [legend_name(r.run, r.name) for r in runs] + [n for t in tss for n in (t.name, t.band)]
        items = [handle[n] for n in names]
        if opens[c]:
            items.append(tuple(opens[c]))
            names.append(OPEN)
        leg = fig.legend(items, names, bbox_to_anchor=(0.01 + 0.5 * c, below - 0.008), title=legend_title, **style)
        leg.get_title().set_color(SC.INK)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.15)
    print("wrote", OUT)
    print(table())
    print()
    print(table_one_change())
    print()
    print(table_fb32())


if __name__ == "__main__":
    main()
