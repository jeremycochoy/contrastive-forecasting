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
}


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

    counts, missing = {}, []
    seen = set()
    for kind, item in old_items():
        key = norm(item)
        if key in seen:
            continue
        seen.add(key)
        counts[kind] = counts.get(kind, 0) + 1
        if not any(key in text for text in corpus):
            missing.append((kind, item))

    lines = ["Move check: old report at %s against the union of" % OLD_REF,
             "timestral_backbone.md, details.json and EXECUTION_LOG.md.", ""]
    total = sum(counts.values())
    for kind in sorted(counts):
        lines.append(f"{kind}: {counts[kind]} items")
    lines += [f"total: {total} items", f"missing: {len(missing)} items", ""]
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
