"""The move check of the report of 2026-12-01.

The script compares the old report (`git show fb7ffcc1:...`) with the
union of the new report, all the strings of `details.json` and
`EXECUTION_LOG.md`. The items are each sentence, each table row, each
code line, each backtick path and each quote of the user. The output
goes to `results/move_check.txt`: the counts, then each missing item.
Run: `python3 scripts/move_check.py`.
"""
import json
import re
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OLD_REF = "fb7ffcc1"
OLD_PATH = "reports/2026-12-01_timestral_backbone/timestral_backbone.md"

# Items that the move changes, each with its written reason.
KNOWN_DROPS = {
    "| cf-513q (vast 65310250) | RTX 5090 | Mexico | 0.548 | 0.0026 | "
    "the synthetic-only run (`timestral_w8192_align_rep1c_synth`) from step 0 |":
        "the results of 2026-12-13 extend this server row: the run cell now ends "
        "with 'to its 120k save, then destroyed (2026-12-13 18:35 UTC)'",
    "# 2026-12-11 11:12:58 to 15:22:20 UTC). The run trains on cf-513q since "
    "2026-12-11 17:00:01 UTC, with the":
        "report review 125, item 1: the run ended; the comment now gives the "
        "training period on cf-513q, from 17:00:01 UTC to the 120k save",
    "# stops 10k, 25k, 50k, 75k, 160k, 240k and 320k "
    "(results/timestral_w8192_align_rep1c_synth/run.env,":
        "report review 125, item 1: the planned stops gave way to the scored "
        "stops 10k, 25k, 50k, 75k and 120k",
    "# results/timestral_w8192_align_rep1c_synth/start_record.txt). "
    "Its last scored stop, 75k, scores":
        "report review 125, item 1: 75k is no longer the last scored stop; "
        "the comment now gives the 120k scores",
    "# 0.8733 GM-MASE and 0.5889 GM-CRPS at the full context of 8,192 values":
        "report review 125, item 1: the comment now gives the 120k scores, "
        "0.8882 GM-MASE and 0.5981 GM-CRPS; the 75k scores stay in the findings",
    "# (results/timestral_w8192_align_rep1c_synth/stop_75k.md).":
        "report review 125, item 1: the source of the comment is now "
        "stop_120k.md; stop_75k.md stays in the findings",
    "# stop, 10k, scores 0.8650 GM-MASE and 0.5986 GM-CRPS "
    "at the full context of 8,192 values":
        "a later stop of the run: the comment gives the scores of its last "
        "scored stop; the 10k values stay in the findings",
    "# (results/timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth/"
    "stop_10k.md). Its heads run with":
        "a later stop of the run: the source of the comment is the record "
        "of its last scored stop; the 10k values stay in the findings",
    "# user of 2026-12-12 20:04:01 to 20:13:50 UTC). The run trains on "
    "cf-513s since 2026-12-12 20:42:18 UTC, with":
        "the run ended at its 75k save: the comment now gives the training "
        "period in the past tense, 'trained on cf-513s from'",
    "# full-context GM-MASE more than 0.0186 above the best earlier stop, "
    "from 50k on. Its last scored":
        "the run ended at 75k: the comment now says 'It ended at its 75k "
        "save' and gives the 75k scores; the 50k values stay in findings[3]",
    "| cf-513s (vast 65512483) | RTX 5090 | Taiwan | 0.5933 | 0.0013 | "
    "the contrastive loss run on synthetic rows only "
    "(`timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth`) from step 0 |":
        "the run ended at 75k: the row now ends with 'to its 75k save, "
        "then destroyed (2026-12-14 12:39 UTC)'",
    "# the stops 10k, 25k, 50k, 75k, 160k, 240k and 320k "
    "(results/timestral_w8192_tau25_cw20_matched_norep_sigregh0025_synth/run.env,":
        "the run ended at 75k, so the later stops are only planned: the "
        "comment now says 'the planned stops 10k, 25k, 50k, 75k, 160k, "
        "240k and 320k'",
    "- The released Timestral-5M reference uses a context of 8,192 values, "
    "longer than our runs.":
        "report review 152, gap 3: phase 2 of the width-192 run trains at "
        "window 32,768, so 'longer than our runs' is false; the limits entry "
        "now says 'Our runs use windows of 1,024 to 32,768 values'",
    'At its 75k stop, the L_align run with covariates, L_rep weight 1 and a constant positive has a better full-context GM-MASE than L_align at window 4,096 (−0.0204), beyond the noise.':
        "round 108, then round 110 (report review 156, item 9): the user (2026-12-16 11:32:47 UTC) names --rep-positive constant 'L_Rep with positive pair removed or L_Rep No Trivial Positive'; the text now says 'the L_align run with covariates and L_rep 1, positive pair removed'",
    'At 75k, the L_align run with covariates, L_rep weight 1 and a constant positive has the lowest full-context GM-CRPS (0.5484) of all the Timestral backbone runs of the report at that stop.':
        "round 108, then round 110 (report review 156, item 9): the user (2026-12-16 11:32:47 UTC) names --rep-positive constant 'L_Rep with positive pair removed or L_Rep No Trivial Positive'; the text now says 'the L_align run with covariates and L_rep 1, positive pair removed'",
    '| cf-513m (vast 65111989) | RTX 5090 | California | 0.8409 | 0 | the L_align run with covariates, L_rep weight 1 and a constant positive (`timestral_w4096_align_cov_rep1c`) from step 0 to its 80k save, then destroyed (2026-12-11 05:39 UTC) |':
        "round 108, then round 110 (report review 156, item 9): the user (2026-12-16 11:32:47 UTC) names --rep-positive constant 'L_Rep with positive pair removed or L_Rep No Trivial Positive'; the text now says 'the L_align run with covariates and L_rep 1, positive pair removed'",
    "The reference (4 / 1 / 1) is the window 4,096 contrastive loss run.":
        "round 109, report review 155 item 7: the entry 'Contrastive loss 4 / 1 / 1, "
        "tau 0.3' of terms.definitions now defines this run",
    "The first batch of the loader, by row type.":
        "round 109, report review 155 item 10: the caption now names the loader: "
        "'The first batch of the loader of the window-1,024 runs, by row type.'",
    "In the 2 panels of all 97 configurations, 2 bands extend one noise threshold (0.0186 GM-MASE, 0.0105 GM-CRPS) "
    "above and below the 4 / 1 / 1 line and the line of our best Timestral-5M training (`results/score_table.txt`).":
        "round 110, text review 182 item 6: the caption now says 'above and below the line of the 4 / 1 / 1 run "
        "and the line of', then (round 119, report review 165 item 3) 'the Timestral-5M training on the composite mix "
        "with cooldown, 166k steps', then (round 120, text review 192 item 5) 'the 166k-step Timestral-5M training on "
        "the composite mix with cooldown'",
    "From 25k to 75k, L_align at window 4,096 matches our best Timestral-5M training on GM-MASE, within the noise "
    "threshold.":
        "round 119 (report review 165 item 3), then round 120 (text review 192 item 5): the name moves to the end of "
        "its clause: 'From 25k to 75k, the GM-MASE of L_align at window 4,096 is within the noise of the 166k-step "
        "Timestral-5M training on the composite mix with cooldown.'",
    "Against our best Timestral-5M training at the full context, its GM-MASE is +0.0107, within the noise.":
        "round 119 (report review 165 item 3), then round 120 (text review 192 item 5): the name moves to the end of "
        "its clause: 'At the full context, its GM-MASE is +0.0107 against the 166k-step Timestral-5M training on the "
        "composite mix with cooldown, within the noise.'",
    "Weighted parts of the training loss for the window 1,024 runs (top, to 100k) and the window 4,096 runs "
    "(bottom, to 80k), with a line at the code switch.":
        "round 110, report review 156 item 2: the figure has no line at the code switch (an operational event); "
        "the caption ends at '(bottom, to 80k).'",    "GM-MASE and GM-CRPS overall and by term: through 75k for the window 4,096 runs, only 10k for the stopped "
    "contrastive loss run with horizons 1 to 4, and through 100k for the other runs.":
        "round 111, report review 157 item 4: the figure now draws the 2 window 4,096 runs with --context 1024; "
        "the caption now starts 'GM-MASE and GM-CRPS overall and by term, at the context of 1,024 values:'",
    "| Our best Timestral-5M training (value space, at 166k) | — | — | 0.800 | 0.541 | | |":
        "report review 167, item 3: no em dash",
    "| Released Timestral-5M (value space) | — | 8,192 | 0.715 | 0.486 | | |":
        "report review 167, item 3: no em dash",
    "- Context: 1,024 values (64 patches of 16 values), or 4,096 values (256 patches) with `--window 4096`":
        "round 123, report review 169 item 3: the bullet now gives the `--window` of each run (4,096, 8,192 or "
        "32,768 values) and the patch of 16 or 32 values (`--patch`)",
    "- EMA tau: a linear ramp of the teacher momentum from 0.99995 to 1 over `--steps 166000`":
        "round 123, report review 169 item 3: the ramp spans the `--steps` of each run (166,000 at windows 1,024 "
        "and 4,096, 80,000 for the 6 width-192 EMA-ramp runs)",
    "At 75k, its GM-MASE (0.7880, `results/timestral_w4096_tau25_cw20/scores.csv`) is the lowest of all the "
    "Timestral backbone runs of the report, at any stop.":
        "round 129, report review 177 item 2: with the Timestral decode, the window-32,768 run with forecast "
        "blocks of up to 1,024 values has a lower full-context GM-MASE (0.7849 at 80k). The sentence now ends 'is"
        " the lowest full-context GM-MASE with our decode in the report, at any stop.'",
    "Its best stop is 25k, where its full-context GM-CRPS (0.5474) is the lowest of all the Timestral backbone "
    "runs of the report, at any stop.":
        "round 129, report review 177 item 3: 2 full-context GM-CRPS values with the Timestral decode are lower "
        "(0.5457 and 0.5464). The sentence now ends 'is the lowest with our decode in the report, at any stop.'",
    "Of the Timestral backbone runs of the report, only the run with no representation pair at 25k (0.5474) has a"
    " lower full-context GM-CRPS than this 25k score (`results/scores.csv` and the `scores.csv` of each run "
    "folder).":
        "round 129, report review 177 item 3: the sentence now starts 'With our decode, only the run with no "
        "representation pair at 25k (0.5474)'",
    "Its 75k full-context GM-MASE is the lowest of all the Timestral backbone runs of the report, at any stop.":
        "round 129, report review 177 item 2: the sentence now ends 'is the lowest with our decode in the report,"
        " at any stop.'",
    "The 25k GM-CRPS of the run with no representation pair (0.5474) is the lowest at any stop.":
        "round 129, report review 177 item 3: the sentence now ends '(0.5474) is the lowest with our decode, at "
        "any stop.'",
    "The run diverges at 125k: its full-context GM-MASE is 0.0236 above its best stop, more than the noise "
    "threshold.":
        "round 130, text review 208 item 1: a new paragraph starts at this sentence, and the sentence now starts "
        "'The 20 / 0.025 / 0.25, tau 2.5 run diverges at 125k'",
}

# Phrases that a later round renamed in place, applied in this order. An old item that is
# missing as written, but present after these replacements, counts as renamed.
RENAMES = [
    ("the reference 4 / 1 / 1", "the 4 / 1 / 1 run"),
    ("The 4 / 1 / 1 reference", "The 4 / 1 / 1 run"),
    ("the reference command", "the command of the 4 / 1 / 1 run"),
    ("4 / 1 / 1 (reference)", "Contrastive loss 4 / 1 / 1, tau 0.3"),
    ("the 4 / 1 / 1 line", "the line of Contrastive loss 4 / 1 / 1, tau 0.3"),
    ("ontrastive loss tau 0.3, horizons 1 to 32, window 4,096",
     "ontrastive loss 4 / 1 / 1, tau 0.3, horizons 1 to 32, window 4,096"),
    ("the reference", "the 4 / 1 / 1 run"),
]
RENAME_REASON = ("round 109, report review 155 item 7: one name for timestral_w4096_tau03, "
                 "'Contrastive loss 4 / 1 / 1, tau 0.3' (in sentences: 'the 4 / 1 / 1 run')")
# Round 119, report review 165 item 3: the level line of composite_lr1e-3_cool20-step166000 has its provenance as its
# name, with no "best". 3 Timestral-5M trainings of plots/scores_p32.png score lower at 80k. Round 120, text review 192
# item 5: in a sentence, the name has no comma.
RENAMES_166K = [("our best Timestral-5M training",
                 "the 166k-step Timestral-5M training on the composite mix with cooldown"),
                ("Our best Timestral-5M training (value space, at 166k)",
                 "Timestral-5M, composite mix with cooldown, 166k steps (value space)")]
RENAME_166K_REASON = ("round 119, report review 165 item 3, then round 120, text review 192 item 5: 'our best "
                      "Timestral-5M training' is now 'the 166k-step Timestral-5M training on the composite mix with "
                      "cooldown' (in a table row: 'Timestral-5M, composite mix with cooldown, 166k steps (value space)')")


def renamed(item, renames=RENAMES):
    for old, new in renames:
        item = item.replace(old, new)
    return item


def norm(text):
    """Remove the markdown emphasis and image marks, collapse the spaces."""
    text = text.replace("*", "").replace("![](", "(")
    return " ".join(text.split())


def json_strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from json_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from json_strings(value)


def old_items():
    """(kind, item) pairs from the old report."""
    old = subprocess.run(
        ["git", "-C", str(EXP), "show", f"{OLD_REF}:{OLD_PATH}"],
        check=True, capture_output=True, text=True).stdout
    in_code = False
    for line in old.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if not stripped:
            continue
        if in_code:
            yield "code line", stripped
            continue
        if stripped.startswith("#"):
            continue  # a heading is structure, not a fact
        if stripped.startswith("|"):
            if not set(stripped) <= {"|", "-", " "}:
                yield "table row", stripped
            continue
        for sentence in re.split(r'(?<=[.?!])\s+(?=[A-Z"`(\d])', stripped):
            if sentence.strip():
                yield "sentence", sentence.strip()
    for path in re.findall(r"`[^`\n]+`", old):
        yield "path or code", path
    for quote in re.findall(r'"[^"\n]+"', old):
        yield "user quote", quote


def main():
    corpus = [
        norm((EXP / "timestral_backbone.md").read_text()),
        norm((EXP / "EXECUTION_LOG.md").read_text()),
    ] + [norm(s) for s in json_strings(json.loads((EXP / "details.json").read_text()))]

    counts, missing, lines_renamed = {}, [], []
    seen = set()
    for kind, item in old_items():
        key = norm(item)
        if key in seen:
            continue
        seen.add(key)
        counts[kind] = counts.get(kind, 0) + 1
        if not any(key in text for text in corpus):
            new = norm(renamed(item))
            if new != key and any(new in text for text in corpus):
                lines_renamed.append(f"[RENAMED, reason: {RENAME_REASON}] ({kind}) {item}")
                continue
            both = norm(renamed(renamed(item), RENAMES_166K))
            if both != key and any(both in text for text in corpus):
                reason = RENAME_166K_REASON if both == norm(renamed(item, RENAMES_166K)) else (
                    f"{RENAME_REASON}, then {RENAME_166K_REASON}")
                lines_renamed.append(f"[RENAMED, reason: {reason}] ({kind}) {item}")
                continue
            missing.append((kind, item))

    lines = ["Move check: old report at %s against the union of" % OLD_REF,
             "timestral_backbone.md, details.json and EXECUTION_LOG.md.", ""]
    total = sum(counts.values())
    for kind in sorted(counts):
        lines.append(f"{kind}: {counts[kind]} items")
    lines += [f"total: {total} items", f"renamed: {len(lines_renamed)} items",
              f"missing: {len(missing)} items", ""] + lines_renamed
    for kind, item in missing:
        reason = KNOWN_DROPS.get(norm(item))
        tag = f"DROPPED, reason: {reason}" if reason else "MISSING"
        lines.append(f"[{tag}] ({kind}) {item}")
    unexplained = [i for _, i in missing if norm(i) not in KNOWN_DROPS]
    lines += ["", f"unexplained: {len(unexplained)} items",
              "RESULT: " + ("PASS" if not unexplained else "FAIL")]
    out = EXP / "results/move_check.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print("wrote", out)
    return 0 if not unexplained else 1


if __name__ == "__main__":
    raise SystemExit(main())
