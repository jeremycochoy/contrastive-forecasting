"""Accept every blue mark of the section files: \\chgb{X} becomes X, and the lines
\\begin{chgbblock} and \\end{chgbblock} go. main.tex keeps its macros, for the next round.
Then it saves the accepted sections in accepted_<label>/sections: check_green.py takes the newest
accepted_* folder (by name) as the text with no mark.

    python3 accept_marks.py <label>        # for example 2026-12-24_arxiv_v2

All or nothing: it writes no file if a mark does not close, if a mark is left outside the comments,
or if a file changed while it ran. It keeps a space, or adds {}, where a command name would
otherwise run into the next word (\\quad\\chgb{with} must not become \\quadwith).
Check after it, each time: the text of the PDF built with \\NOCHG before it is the text of the
normal build after it (pdftotext, then cmp).
"""
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from redmarks import match  # noqa: E402  (brace matching that skips escaped braces and comments)

PAPER = HERE.parent.parent
BLOCK_LINE = re.compile(r"^[ \t]*\\(?:begin|end)\{chgbblock\}[ \t]*\n", re.M)


def in_comment(t, i):
    """True if t[i] is in a comment: an unescaped % before it on its line."""
    line = t[t.rfind("\n", 0, i) + 1:i]
    k = 0
    while k < len(line):
        if line[k] == "\\":
            k += 2
            continue
        if line[k] == "%":
            return True
        k += 1
    return False


def ends_with_command_name(s):
    """True if s ends with a command name made of letters (\\quad), not with \\\\ and letters."""
    m = re.search(r"(\\+)[A-Za-z]+$", s)
    return bool(m) and len(m.group(1)) % 2 == 1


def accept(t):
    out, i, n = "", 0, 0
    for m in re.finditer(r"\\chgb\{", t):
        if m.start() < i or in_comment(t, m.start()):
            continue
        end = match(t, m.end() - 1)
        x, inner, _ = accept(t[m.end():end])     # a mark inside a mark: accept it too
        n += inner
        out += t[i:m.start()]
        if ends_with_command_name(out) and x[:1].isalpha():
            out += " "
        elif ends_with_command_name(out) and x[:1].isspace():
            out += "{}"
        out += x
        nxt = t[end + 1:end + 2]
        if ends_with_command_name(x) and (nxt.isalpha() or nxt.isspace()):
            out += "{}"
        i, n = end + 1, n + 1
    out += t[i:]
    out, blocks = BLOCK_LINE.subn("", out)
    return out, n, blocks


def live(t):
    return re.sub(r"(?<!\\)%[^\n]*", "", t)


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}[\w-]*", sys.argv[1]):
        sys.exit(__doc__)
    dest = HERE / f"accepted_{sys.argv[1]}" / "sections"
    if dest.exists():
        sys.exit(f"{dest} exists already")
    files = sorted((PAPER / "sections").glob("*.tex"))
    orig, new, total = {}, {}, [0, 0]
    for f in files:
        orig[f] = f.read_text()
        new[f], n, b = accept(orig[f])
        total[0] += n
        total[1] += b
        left = re.findall(r"\\chgb\{|chgbblock", live(new[f]))
        if left:
            sys.exit(f"{f.name}: {len(left)} marks left outside the comments. Nothing written.")
    for f in files:
        if new[f] == orig[f]:
            continue
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(new[f])
        if f.read_text() != orig[f]:
            tmp.unlink()
            sys.exit(f"{f.name} changed while this ran. Stopped: the files before it are written.")
        os.replace(tmp, f)
    dest.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, dest / f.name)
    (dest.parent / "README.txt").write_text(
        f"The section files after the blue marks were accepted ({sys.argv[1]}): {total[0]} marks and "
        f"{total[1]} block lines.\nThe baseline of check_green.py: the newest accepted_* folder.\n")
    print(f"accepted {total[0]} marks and {total[1]} chgbblock lines in {len(files)} files; baseline {dest}")


if __name__ == "__main__":
    main()
