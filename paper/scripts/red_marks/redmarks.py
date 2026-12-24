"""Turn the latexdiff output (old = arXiv version, new = current source with \chg marks) into the current
source plus red marks: \del{...} for removed text, a delblock for removed display math. Writes merged files and
checks that the merged file without its red marks is the current file (whitespace aside).
Usage: python3 redmarks.py <old dir> <new dir> <latexdiff out dir> <merged dir> name..."""
import re, sys
from pathlib import Path

def match(s, i):
    """Index of the brace that closes the one at s[i]. Skips escaped braces and comments."""
    assert s[i] == "{", s[i:i+20]
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2; continue
        if c == "%":
            k = s.find("\n", j); j = len(s) if k < 0 else k + 1; continue
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return j
        j += 1
    raise ValueError("unbalanced at " + s[i:i+80])

def strip_red(s):
    """The text without its red marks."""
    s = re.sub(r"(?ms)^\\begin\{delblock\}\n.*?^\\end\{delblock\}\n?", "", s)
    out, i = [], 0
    for m in re.finditer(r"\\del\{|\\delfigure\{", s):
        pass
    while True:
        k = s.find("\\del{", i)
        if k < 0: out.append(s[i:]); break
        out.append(s[i:k]); j = match(s, k + 4); i = j + 1
    return "".join(out)

norm = lambda t: re.sub(r"\s+", " ", re.sub(r"(?m)%.*$", "", t)).strip()

MATH_ENVS = "displaymath|eqnarray\\*|eqnarray|equation\\*|equation|align\\*|align"

def convert(s, log):
    # Lines of deleted commands that latexdiff comments out: drop them (log the figures and the tables).
    for line in re.findall(r"(?m)^\s*%DIFDELCMD < (.*)$", s):
        if re.search(r"\\begin\{(figure|table)|\\includegraphics|\\midrule|\\\\\s*$|&", line):
            log.append("DELCMD " + line.strip()[:100])
    s = re.sub(r"(?m)^[ \t]*%DIFDELCMD <.*\n", "", s)
    s = re.sub(r"%DIFDELCMD <[^\n]*", "", s)
    # Citations that latexdiff boxes.
    s = re.sub(r"\\mbox\{%DIFAUXCMD\n(\\cite[pt]?\{[^{}]*\})\s*\}\\hspace\{0pt\}%DIFAUXCMD\n", r"\1", s)
    # The counters of deleted headings.
    s = re.sub(r"(?m)^\\addtocounter\{[a-z]+\}\{-1\}%DIFAUXCMD\n", "", s)
    # A deleted section heading: a red line in bold, with no number.
    s = re.sub(r"\\(sub)*section\{\\DIFdel\{([^{}]*)\}\}\s*%DIFAUXCMD\n",
               lambda m: "\n\\del{\\textbf{" + m.group(2) + "}}\n\n", s)
    # A deleted run-in heading, and deleted text inside \emph, \textbf or \textit: the mark goes outside.
    s = re.sub(r"\\paragraph\{\\DIFdel\{([^{}]*)\}\}", r"\\DIFdel{\\textbf{\1}}", s)
    while True:
        mm = re.search(r"\\(emph|textbf|textit)\{\\DIFdel(FL)?\{", s)
        if not mm: break
        a = mm.start(); inner_open = mm.end() - 1
        inner_close = match(s, inner_open); outer_close = match(s, a + len(mm.group(1)) + 1)
        if outer_close != inner_close + 1: s = s[:a] + "\\" + mm.group(1) + "{\\DIFdelX{" + s[mm.end():]; continue
        s = s[:a] + "\\DIFdel{\\" + mm.group(1) + "{" + s[inner_open + 1:inner_close] + "}}" + s[outer_close + 1:]
    s = s.replace("\\DIFdelX{", "\\DIFdel{")
    # A deleted \[ ... \] display.
    while True:
        mm = re.search(r"\\\[\s*\\DIFdel\{", s)
        if not mm: break
        close = match(s, mm.end() - 1)
        tail = re.match(r"\s*\\\]%DIFAUXCMD\n?", s[close + 1:])
        if not tail: break
        body = s[mm.end():close]
        s = s[:mm.start()] + "\n\\begin{delblock}\n\\[" + body + "\\]\n\\end{delblock}\n" + s[close + 1 + tail.end():]
    # Deleted display math: a delblock with the old equation, no label, no marks.
    def math_block(m):
        body = m.group(2)
        body = re.sub(r"\\DIFdel(FL)?\{", "{", body)
        body = re.sub(r"\\label\{[^{}]*\}", "", body)
        body = re.sub(r"%DIF[A-Z]*[^\n]*", "", body)
        env = m.group(1)
        env = {"displaymath": "equation*", "eqnarray*": "align*", "eqnarray": "align*",
               "equation": "equation*", "align": "align*"}.get(env, env)
        return "\n\\begin{delblock}\n\\begin{" + env + "}" + body + "\\end{" + env + "}\n\\end{delblock}\n"
    s = re.sub(r"\\begin\{(" + MATH_ENVS + r")\}((?:(?!\\end\{(?:" + MATH_ENVS + r")\}).)*?\\DIFdel(?:(?!\\end\{(?:"
               + MATH_ENVS + r")\}).)*)\\end\{\1\}%DIFAUXCMD\n?", math_block, s, flags=re.S)
    s = re.sub(r"\\\[%DIFAUXCMD\n((?:(?!\\\]).)*?)\\\]%DIFAUXCMD\n?",
               lambda m: math_block(type("M", (), {"group": lambda self, k: {1: "displaymath", 2: m.group(1)}[k]})()),
               s, flags=re.S)
    # The begin and end markers.
    s = re.sub(r"\\DIF(add|del)(begin|end)(FL)? ?", "", s)
    # \DIFadd{X} -> X, and \DIFdel{X} -> \del{X}
    out, i = [], 0
    pat = re.compile(r"\\DIF(add|del)(FL)?\{")
    while True:
        m = pat.search(s, i)
        if not m: out.append(s[i:]); break
        out.append(s[i:m.start()])
        j = match(s, m.end() - 1)
        inner = s[m.end():j]
        if m.group(1) == "add":
            if re.search(r"[A-Za-z0-9]", re.sub(r"\\chg\{|\\[A-Za-z]+", "", inner)) and "\\chg{" not in inner:
                log.append("ADD-NOT-GREEN " + inner.strip()[:100].replace("\n", " "))
            out.append(inner)
        else:
            inner = re.sub(r"%DIF[A-Z]*[^\n]*\n?", "", inner)
            if re.search(r"\\\[|\\\]|\\begin\{|\\end\{|\\item|\\\\", inner):
                log.append("DEL-STRUCT " + inner.strip()[:100].replace("\n", " "))
            parts = re.split(r"\n\s*\n", inner)
            pieces = []
            for k, part in enumerate(parts):
                if part.strip():
                    pieces.append("\\del{" + part.strip() + "}")
                else:
                    pieces.append(part)
            out.append("\n\n".join(pieces))
        i = j + 1
    s = "".join(out)
    s = re.sub(r"%DIFAUXCMD", "", s)
    left = re.findall(r"\\DIF[A-Za-z]+|DIFDELCMD|DIFAUXCMD", s)
    if left: log.append("LEFT " + " ".join(sorted(set(left))))
    return s

if __name__ == "__main__":
    old, new, ldo, merged = map(Path, sys.argv[1:5])
    merged.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[5:]:
        log = []
        s = convert((ldo / name).read_text(), log)
        (merged / name).write_text(s)
        same = norm(strip_red(s)) == norm((new / name).read_text())
        print(f"== {name}: red marks {s.count(chr(92)+'del{')}, blocks {s.count('begin{delblock}')}, "
              f"same text without the red marks: {same}")
        for line in log: print("   " + line)
