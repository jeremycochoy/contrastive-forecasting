"""Find new text that has no blue mark: a word of the paper that is not in the accepted text
(ACCEPTED) and is outside every \\chgb{...}.

Round of 2026-12-23, the language pass. The user: "Remove the color for current consolidated
paper. Then in a new color, analyze and eventually if the recommendation is good do the language
improvement changes." All the green of the earlier rounds is accepted: ACCEPTED holds the section
files with no mark. The new mark is \\chgb (blue), and chgbblock for display math. A green mark
(\\chg, chgblock) or a red mark (\\del, delblock, \\delfigure, \\deltable) left outside a comment
stops it too.

    python3 check_green.py            # all the section files. Exit code 1 if a word has no mark

For each file: A = the accepted text, C = the current text with the blue marks removed (with their
content). If each new word is blue, C keeps only old words, in their old order. So each word that
C adds to A is new text with no blue mark. The comments do not count. A file that is not in
ACCEPTED must be blue from its first word to its last.
It also warns (a line with ⚠️, the exit code does not change) when the blue text of one paragraph
gives more than MAX_NUMBERS numbers. The user's rule: the tables hold the numbers, and the text
says what they mean.
"""
import difflib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from redmarks import match  # noqa: E402  (brace matching)

PAPER = HERE.parent.parent
# The old text of this round: the section files of the newest accepted_* folder (by name). The first
# one holds the text after the green was accepted (2026-12-23). accept_marks.py writes the next ones.
_BASES = sorted(HERE.glob("accepted_*/sections"))
ACCEPTED = _BASES[-1] if _BASES else HERE / "accepted_MISSING" / "sections"
LABEL = ACCEPTED.parent.name.removeprefix("accepted_")
# The marks of the earlier rounds: none is left, and one is an error.
OLD_MARKS = re.compile(r"\\chg\{|\{chgblock\}|\\del\{|delblock|\\delfigure|\\deltable")


def no_comments(t):
    return re.sub(r"(?<!\\)%[^\n]*", "", t)


def no_mark(t):
    """t without each \\chgb{...} and chgbblock (new display math), content included."""
    t = re.sub(r"\\begin\{chgbblock\}.*?\\end\{chgbblock\}", " ", t, flags=re.S)
    out, i = [], 0
    for m in re.finditer(r"\\chgb\{", t):
        if m.start() < i:
            continue
        end = match(t, m.end() - 1)          # index of the closing brace
        out.append(t[i:m.start()]); i = end + 1
    out.append(t[i:])
    return "".join(out)


def no_calls(t, names):
    """t without each call of the commands names, with all their brace and bracket arguments."""
    out, i = [], 0
    for m in re.finditer(r"\\(" + "|".join(names) + r")\*?(?![A-Za-z])", t):
        if m.start() < i:
            continue
        j = m.end()
        while True:
            k = j
            while k < len(t) and t[k] in " \t\n":
                k += 1
            if k < len(t) and t[k] == "[":
                j = t.index("]", k) + 1
            elif k < len(t) and t[k] == "{":
                j = match(t, k) + 1
            else:
                break
        out.append(t[i:m.start()]); i = j
    out.append(t[i:])
    return "".join(out)


# Calls whose arguments are names, not text: a change there shows no word.
NAME_CALLS = ["label", "ref", "eqref", "cite", "citep", "citet", "includegraphics", "input", "url",
              "begin", "end", "setlength", "resizebox", "hspace", "vspace"]


def words(t):
    """The words and the numbers of t, with no comment, no command name and no name argument."""
    t = no_calls(no_comments(t), NAME_CALLS)
    t = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", " ", t)              # a table rule: no word
    t = re.sub(r"\\multicolumn\{[^}]*\}\{[^}]*\}", " ", t)              # its count and its column: no word
    t = re.sub(r"\\(?:sub)*section\*?\[[^\]]*\]", " ", t)          # the short title: no word of the page
    t = re.sub(r"[0-9.]+\\(?:linewidth|textwidth|columnwidth)", " ", t)  # a width: no word
    t = re.sub(r"(\\[A-Za-z@]+\*?)(?:\s*\[[^\]]*\])+", r"\1", t)        # bracket arguments: layout, no word
    t = re.sub(r"\\[A-Za-z@]+\*?", " ", t)
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+(?:[.,][0-9]+)*", t)]


def old_marks():
    """The green and red marks left outside the comments, in the sections and in main.tex."""
    found = []
    for f in sorted((PAPER / "sections").glob("*.tex")) + [PAPER / "main.tex"]:
        for k, line in enumerate(f.read_text().splitlines(), 1):
            live = re.sub(r"(?<!\\)%.*$", "", line)
            if OLD_MARKS.search(live):
                found.append(f"⚠️ GREEN OR RED: {f.relative_to(PAPER)}:{k}: {live.strip()[:120]}")
    return found


# The user's rule: the tables hold the numbers. The text says what they mean, and gives a number
# only to point at something very important.
MAX_NUMBERS = 2
NUMBER = re.compile(r"\$\s*[0-9][0-9.,{}\\%]*\s*\$")   # $0.13$, $12{,}178$, $95\%$, but not $6 + 6$


def many_numbers(name):
    """The paragraphs of running text whose blue part gives more than MAX_NUMBERS numbers.
    Tables and figures, with their captions, may hold numbers: they are left out."""
    t = no_comments((PAPER / "sections" / name).read_text())
    t = re.sub(r"\\begin\{(table|figure)(\*?)\}.*?\\end\{\1\2\}", " ", t, flags=re.S)
    found = []
    for par in re.split(r"\n\s*\n", t):
        if "\\chgb{" not in par:
            continue
        short = " ".join(par.split())[:90]
        try:
            n = len(NUMBER.findall(par)) - len(NUMBER.findall(no_mark(par)))
        except Exception as e:   # a brace that does not close here: say so, never skip in silence
            found.append(f"⚠️ {name}: cannot count the numbers ({type(e).__name__}) of: {short}")
            continue
        if n > MAX_NUMBERS:
            found.append(f"⚠️ {name}: {n} numbers in the blue text of one paragraph: {short}")
    return found


def check(name):
    cur = (PAPER / "sections" / name).read_text()
    base = ACCEPTED / name
    old = base.read_text() if base.exists() else ""
    a, c = words(old), words(no_mark(no_comments(cur)))
    found = []
    sm = difflib.SequenceMatcher(None, a, c, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("insert", "replace"):
            new = " ".join(c[j1:j2])
            ctx = " ".join(c[max(0, j1 - 6):j1])
            found.append(f"{name}: ...{ctx[-70:]} [{new[:160]}]")
    return found


def main():
    if sys.argv[1:]:
        print(__doc__) if sys.argv[1:] in (["-h"], ["--help"]) else print(f"check_green.py: no argument, got {sys.argv[1:]}")
        sys.exit(0 if sys.argv[1:] in (["-h"], ["--help"]) else 2)
    if not ACCEPTED.is_dir():
        sys.exit(f"⚠️ the accepted text is missing: {ACCEPTED}")
    names = sorted(p.name for p in (PAPER / "sections").glob("*.tex"))
    found = [f for n in names for f in check(n)]
    for f in found:
        print("NO BLUE:", f)
    print(f"{len(found)} new pieces of text with no blue mark in {len(names)} files")
    marks = old_marks()
    for f in marks:
        print(f)
    print(f"{len(marks)} green or red marks (all accepted on 2026-12-23)")
    print(f"baseline: accepted_{LABEL}")
    many = [f for n in names for f in many_numbers(n)]
    for f in many:
        print(f)
    print(f"{len(many)} paragraphs of blue text give more than {MAX_NUMBERS} numbers (a warning only)")
    sys.exit(1 if found or marks else 0)


if __name__ == "__main__":
    main()
