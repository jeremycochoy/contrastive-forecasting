"""The move of the report of 2026-12-01 to the new form (rnd PR #959).

The script reads the old report at the commit fb7ffcc1 with `git show`.
It routes each old sentence, unchanged, to `details.json` or to
`EXECUTION_LOG.md`. The new 50-word report is a separate file.
Run from anywhere: `python3 scripts/build_details.py`.
`scripts/details_scores.py` then fills the `scores` of each run from
`results/<run>/scores.csv`. `scripts/move_check.py` checks the move.

The script made the move once. Do not run it again: it writes the state
of the move commit, and the rounds after the move edit `details.json`
and `EXECUTION_LOG.md` directly.
"""
import json
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OLD_REF = "fb7ffcc1"
OLD_PATH = "reports/2026-12-01_timestral_backbone/timestral_backbone.md"
OLD_URL = ("https://github.com/jeremycochoy/contrastive-forecasting/blob/"
           "fb7ffcc1b1583187182e0a01d9857849ffb4d577/"
           "reports/2026-12-01_timestral_backbone/timestral_backbone.md")

OLD = subprocess.run(["git", "-C", str(EXP), "show", f"{OLD_REF}:{OLD_PATH}"],
                     check=True, capture_output=True, text=True).stdout
LINES = OLD.split("\n")


def P(n):
    """Line n of the old report, 1-indexed."""
    return LINES[n - 1]


def R(a, b):
    """Lines a to b of the old report, joined, 1-indexed, both ends included."""
    return "\n".join(LINES[a - 1:b])


def seg(n, start, end):
    """The part of line n from the marker `start` to the marker `end`, both included."""
    line = P(n)
    i = line.index(start)
    j = line.index(end, i) + len(end)
    return line[i:j]


def head(n, marker):
    """Line n up to the marker, not included."""
    line = P(n)
    return line[:line.index(marker)].rstrip()


def tail(n, marker):
    """Line n from the marker, included."""
    line = P(n)
    return line[line.index(marker):]


def caption(n):
    """A caption line, with the emphasis stars removed."""
    return P(n).strip().strip("*")


# ---------------------------------------------------------------- figures

FIGURES = {
    "plots/scores_w4096.png": {"caption": caption(6)},
    "plots/scores_by_term.png": {"caption": caption(35)},
    "plots/loss_parts_w4096_weights.png": {"caption": caption(46)},
    "plots/pull_cw1.png": {"caption": caption(55)},
    "plots/tau_sweep_50k.png": {"caption": caption(60)},
    "plots/loss_changes.png": {"caption": caption(81)},
    "plots/loss_parts.png": {"caption": caption(301), "notes": [P(303), P(305)]},
    "plots/data_check.png": {"caption": caption(310), "notes": [P(312)]},
}

# ---------------------------------------------------------------- runs


def run(label, command, code, state, findings, orders=None):
    return {"label": label, "orders": orders or [], "command": command,
            "code": code, "state": state, "scores": None, "findings": findings}


RUNS = {
    "timestral_query_align": run(
        "L_align, horizons 1 to 4 (stopped)", "the command of timestral_dhf8_align, "
        "with the run name timestral_query_align, on code with blocks of 1 to 4 patches",
        "", "ended at its planned 100k save",
        [head(395, "The user stopped")]),
    "timestral_query_tau03": run(
        "contrastive loss tau 0.3, horizons 1 to 4 (stopped)",
        "the command of timestral_dhf8_tau03, with the run name timestral_query_tau03, "
        "on code with blocks of 1 to 4 patches",
        "", "stopped at step 22,848", [],
        orders=[tail(395, "The user stopped")]),
    "timestral_dhf8_align": run(
        "L_align, horizons 1 to 8, window 1,024", P(524), "1080cb66",
        "stopped by hand after the 100k save",
        [head(391, "For contrastive loss")]),
    "timestral_dhf8_tau03": run(
        "contrastive loss tau 0.3, horizons 1 to 8, window 1,024", P(525), "1080cb66",
        "stopped by hand after the 100k save",
        [tail(391, "For contrastive loss")]),
    "timestral_w4096_align": run(
        "L_align, horizons 1 to 32, window 4,096", P(528) + "\n" + P(533),
        "76227923, then the fast code 0ea3a758 from its 30k save",
        "stopped right after its 80k save", [P(37)]),
    "timestral_w4096_tau03": run(
        "4 / 1 / 1 (the reference), contrastive loss tau 0.3, horizons 1 to 32, window 4,096",
        P(529) + "\n" + P(534), "76227923, then the fast code 0ea3a758 from its 25k save",
        "stopped right after its 80k save", []),
    "timestral_w4096_tau03_sigrege01": run(
        "the 4 / 0.1 / 1 run", P(538), "fc028619", "stopped after step 28,670",
        [head(41, "The 1 / 0.025 / 0.25 run scores")]),
    "timestral_w4096_tau03_cw1": run(
        "the 1 / 0.025 / 0.25 run", P(542), "092c5df1",
        "stopped after its 55k save, diverges at 50k",
        [tail(41, "The 1 / 0.025 / 0.25 run scores"), P(43), P(48), P(57)]),
    "timestral_w4096_tau25_cw1": run(
        "the 1 / 0.025 / 0.25, tau 2.5 run", P(549), "731e47d3",
        "stopped right after its 100k save, diverges from 75k on",
        [P(62), P(64), P(66), P(68), P(70), P(72)]),
    "timestral_w4096_tau03_cw1_dk07": run(
        "the 1 / 0.025 / 0.25, DropKey 0.7 run", P(554), "731e47d3",
        "stopped right after its 50k save, its last stop, with no divergence",
        [P(74), P(76), P(78)],
        orders=[seg(74, "The user, on the tau 0.3 runs (2026-12-04 07:27 UTC)",
                    'drop keys."'),
                seg(78, "The user asked for the stop before its 40k save "
                    "(2026-12-05 21:03 UTC)", 'confirm it diverge."')]),
    "timestral_w4096_tau25_cw20": run(
        "the 20 / 0.025 / 0.25, tau 2.5 run (the weight-20 run)", P(561), "151f228f",
        "stopped right after its 145k save, diverges at 125k",
        [P(3), P(83), P(85), P(87), P(89), P(91), P(93), P(95), P(97), P(99),
         P(101), P(103), P(105), P(107), P(109)],
        orders=[seg(83, 'The user: "OK, at tau 2.5', 'That\'s it."')]),
    "timestral_w4096_tau25_cw20_ema_const": run(
        "the weight-20 run with a constant teacher momentum", P(566), "f12494bc",
        "stopped at step 53,508, with no divergence at 50k, its last stop",
        [P(113), P(115), P(119)],
        orders=[seg(117, "The user, on the plan to stop the run right after its "
                    "55k save (2026-12-07 13:47:14 UTC)", 'enough ?"')]),
    "timestral_w4096_tau25_cw20_ema0": run(
        "the weight-20 run with no teacher", P(571), "f12494bc",
        "stopped at step 43,111, its 40k save pair is the resume point in S3",
        [P(121), P(127), P(131)],
        orders=[seg(111, "The order of the user for the next run "
                    "(2026-12-06 17:44 UTC)", 'teacher schedule."'),
                seg(111, "The user (2026-12-07 13:30 UTC)", 'no teacher."'),
                P(125)]),
    "timestral_w4096_tau25_cw100": run(
        "the weight-100 run", P(577), "f12494bc",
        "stopped at step 145,140, with no divergence through 125k",
        [P(123), P(129), P(135), P(137), P(139), P(141), P(143)],
        orders=[seg(123, "The user, typed in another session and relayed word for "
                    "word (2026-12-07 13:37:32 UTC)", 'One more machine".'),
                seg(123, "The user (2026-12-07 13:48:45 UTC)", 'Thanks."'),
                P(125)]),
    "timestral_w4096_tau25_cw20_matched": run(
        "the weight-20 run with matched negatives", P(583), "3ca9ebd8",
        "ended at step 166,000, diverges at 125k and at 166k",
        [P(149), P(153), P(155), P(157), P(159), P(161), P(163), P(165), P(167),
         P(169), P(171), P(173)],
        orders=[P(151),
                seg(145, "on the order of the user (13:16:36 UTC)",
                    'with this setup."')]),
    "timestral_w4096_tau25_cw20_matched_norep": run(
        "the weight-20 run with matched negatives and no representation pair",
        P(590), "3ca9ebd8", "ended at step 166,000, diverges at 150k and at 166k",
        [P(18), P(179), P(181), P(183), P(185), P(187), P(189), P(191), P(193), P(195),
         P(197), P(199), P(201), P(203)],
        orders=[P(177)]),
    "timestral_w4096_tau25_cw20_matched_norep_dk025": run(
        "the run with no representation pair plus DropKey 0.25", P(598), "3ca9ebd8",
        "ended right after its 110k save, diverges at 100k",
        [P(10), P(211), P(213), P(215), P(217), P(219), P(223), P(225)],
        orders=[P(209),
                seg(211, "the order of the user of 2026-12-11 10:29:44 UTC",
                    'it looks good."')]),
    "timestral_w4096_tau25_cw20_norep_dk025": run(
        "the run with no representation pair, DropKey 0.25 and the default negatives",
        P(606), "3ca9ebd8", "ended right after its 90k save, diverges at 50k and at 75k",
        [P(12), P(233), P(235), P(237), P(239), P(241), P(243), P(245)],
        orders=[P(231)]),
    "timestral_w4096_align_cov_rep1c": run(
        "the L_align run with covariates, L_rep weight 1 and a constant positive",
        P(614) + "\n" + P(621), "8b6a790b (the first start: b587ca3f)",
        "ended at its last step, 166,000, its best full-context GM-MASE is at 75k",
        [P(14), P(16), P(318), P(320), P(322), R(324, 327), P(333), P(348), P(350),
         R(352, 356), P(358), P(360), P(362), P(364), P(370), P(372), R(374, 377),
         P(379), P(381), P(383), P(385)],
        orders=[P(316), P(366)]),
    "timestral_w8192_align_rep1c_synth": run(
        "L_align on synthetic rows only, window 8,192", P(629), "5642826f",
        "trains on cf-513q, its last scored stop is 75k",
        [P(253), P(257), head(259, "This difference is the joint effect"),
         head(261, "At the second pause,"), P(263), P(267)],
        orders=[P(251)]),
    "timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth": run(
        "the contrastive loss on synthetic rows only, window 8,192", P(642), "5642826f",
        "trains on cf-513s, its last scored stop is 10k",
        [P(290), P(294)],
        orders=[P(288)]),
}

# ---------------------------------------------------------------- details.json

DETAILS = {
    "report": {
        "file": "timestral_backbone.md",
        "standard": "rnd PR #959: the report has at most 50 words, the title, "
                    "the headings and the captions included",
        "issue": "contrastive-forecasting#513",
    },
    "about": {
        "scope": "Timestral backbone trainings with the contrastive loss and "
                 "L_align, at windows of 1,024, 4,096 and 8,192 values, scored "
                 "with B4 on the 97 GIFT-Eval configurations.",
        "old_title": P(1).lstrip("# "),
        "old_report": OLD_URL,
        "summary": [P(3), P(8)],
        "runs_in_training": [
            {"run": "timestral_w8192_align_rep1c_synth",
             "state": "trains on cf-513q since 2026-12-11 17:00:01 UTC, with the "
                      "stops 10k, 25k, 50k, 75k, 160k, 240k and 320k"},
            {"run": "timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth",
             "state": "trains on cf-513s since 2026-12-12 20:42:18 UTC"},
        ],
    },
    "terms": {
        "definitions": [P(n) for n in range(20, 28)] + [R(28, 30)],
        "noise_thresholds": "The verdict rule uses training-noise thresholds of "
                            "0.0186 for GM-MASE and 0.0105 for GM-CRPS "
                            "(`results/score_table.txt`).",
        "divergence": [seg(109, "The divergence test", "own best stop."),
                       seg(292, "The stop rule: a divergence is", "from 50k on.")],
    },
    "limits": [
        tail(259, "This difference is the joint effect"),
        seg(157, "Thus its contrastive loss is not comparable",
            "first_rows_check.txt`)."),
        P(27),
        seg(416, "The 2 Timestral-5M rows", "not the latents."),
    ],
    "protocol": {
        "scoring_and_stops": R(645, 669),
        "stop_rules": [tail(292, "The stop rule:"), P(125)],
        "pull_method": [P(52)],
        "fast_code_notes": [P(399), P(412)],
        "score_table_notes": P(416),
        "checks": R(442, 454),
        "setup_commands": R(522, 643),
        "code": R(673, 685),
    },
    "figures": FIGURES,
    "runs": RUNS,
    "tables": {
        "score_table": {"notes": P(416), "table": R(418, 438)},
        "fast_code": {"table": R(401, 410)},
        "w4096_scores": {"table": R(458, 463), "caption": caption(465)},
        "w4096_context1024": {"table": R(467, 509), "caption": caption(511)},
        "w4096_weighted_means": {"table": R(513, 516), "caption": caption(518)},
        "covariates_stops": {"table": R(335, 344), "caption": caption(346)},
        "synthetic_w8192": {"table": R(271, 283), "caption": caption(284)},
    },
}

# ---------------------------------------------------------------- EXECUTION_LOG.md

LOG = f"""# #513 — execution log

Operational events only. The science goes in the report and in
`details.json` (REPORT_STANDARD: "Science, not journey").
The old report at `{OLD_REF}` holds the same sentences in one file.

## Hugging Face tokens

{P(689)}

## The training servers

{R(691, 709)}

{P(711)}

## S3

{P(713)}

## The 20 / 0.025 / 0.25, tau 2.5 run (`timestral_w4096_tau25_cw20`)

{P(111)}

## The constant teacher momentum run (`timestral_w4096_tau25_cw20_ema_const`)

{P(117)}

## The no-teacher run (`timestral_w4096_tau25_cw20_ema0`)

{P(133)}

## The weight-100 run (`timestral_w4096_tau25_cw100`)

{P(145)}

## The weight-20 run with matched negatives and no representation pair

{P(205)}

## The run with no representation pair plus DropKey 0.25

{P(221)}

{P(227)}

## The run with no representation pair, DropKey 0.25 and the default negatives

{P(247)}

## The L_align run with covariates (`timestral_w4096_align_cov_rep1c`)

{P(329)}

{P(331)}

{P(368)}

{P(387)}

## L_align on synthetic rows only (`timestral_w8192_align_rep1c_synth`)

{P(255)}

{tail(259, "At the first pause,")}

{tail(261, "At the second pause,")}

{P(265)}

{P(269)}

## The contrastive loss on synthetic rows only (`timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth`)

{head(292, "The stop rule:")}

{P(296)}
"""


def main():
    (EXP / "details.json").write_text(
        json.dumps(DETAILS, indent=1, ensure_ascii=False) + "\n")
    (EXP / "EXECUTION_LOG.md").write_text(LOG)
    print("wrote", EXP / "details.json")
    print("wrote", EXP / "EXECUTION_LOG.md")


if __name__ == "__main__":
    main()
