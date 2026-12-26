"""Rebuild the red marks of the paper: the text of the arXiv version (commit ARXIV) that the current version removes.

The current source, without its red marks, gives the new text. Git gives the old text. latexdiff finds the removed
pieces, and transplant.py puts them into the new text as \\del{...} (removed text) and delblock (removed display
math), with no other change to the new text. Then the three changed tables get their old version on a red ground
(\\deltable), the removed figures come back in a red frame (\\delfigure), and the red text stops pointing to
labels that no longer exist. main.tex defines the macros. The build with NOCHG drops them all.

Usage: python3 scripts/red_marks/apply_red.py [--check]   (run it from paper/. With --check, it writes
nothing and reports the files that would change.)"""
import re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from redmarks import convert
from transplant import transplant, strip_red, norm2

# Retired on 2026-12-23. The user: "Remove all the red, consolidate all the color in a single color."
# The paper has no red mark any more, and a run would write all of it again. Hard stop, never a warning.
sys.exit("⚠️ apply_red.py is retired (2026-12-23): the paper has one colour only (\\chg, green), and no red. "
         "A run would write all the red marks again. Do not run it.")

PAPER = HERE.parent.parent
ARXIV = "9c9f8dc8"          # the arXiv source of 2026-11-30 (branch paper/article-rewrite)
USAGE = """apply_red.py [--check] [--diff] [--only=name1,name2] [--help]
  (no argument)  write the red marks of all the section files again, from git (the arXiv commit)
  --check        write nothing; say for each file: unchanged or WOULD CHANGE
  --diff         with --check: print the change of each file
  --only=a,b     write only these files (names without .tex)
Any other argument stops the script before it reads or writes a file."""
for _a in sys.argv[1:]:
    if _a in ("-h", "--help"):
        print(USAGE); sys.exit(0)
    if _a not in ("--check", "--diff") and not _a.startswith("--only="):
        sys.exit(f"apply_red.py: unknown argument {_a!r}. Nothing written.\n" + USAGE)
CHECK = "--check" in sys.argv
ONLY = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)  # --only=data,method: write these files only
NAMES = ["abstract", "introduction", "method", "data", "experiments", "results", "ablation", "conclusion",
         "appendix_parameters", "appendix_ablation_curves", "appendix_horizon"]
# appendix_head.tex: removed in this revision. sections/appendix_head_removed.tex shows its old text in red.

def tabular(t, label):
    k = t.index("\\label{" + label + "}")
    a = t.rfind("\\begin{table}", 0, k); b = t.index("\\end{table}", k)
    ta = t.index("\\begin{tabular}", a); tb = t.index("\\end{tabular}", ta) + len("\\end{tabular}")
    return ta, tb, b + len("\\end{table}")

def strip_calls(t):
    """The text without its \\delfigure and \\deltable calls."""
    from redmarks import match
    for cmd, nargs in (("\\delfigure{", 3), ("\\deltable{", 2)):
        while True:
            k = t.find(cmd)
            if k < 0: break
            j = k + len(cmd) - 1
            for a in range(nargs):
                j = match(t, j)
                if a < nargs - 1:
                    j = t.index("{", j + 1)
            t = t[:k] + t[j + 1:]
    return t

def replace_once(s, o, n, what):
    assert s.count(o) == 1, f"{what}: found {s.count(o)} times"
    return s.replace(o, n)

out = {}
def one_punct(t):
    """A red piece that ends with the mark (a period, comma, semicolon or colon) that comes right after it, as text or as the start of a
    green piece, loses that mark: "left\\del{, and ... corpus.}. Each" would show "corpus. ." in the PDF.
    The old text keeps the mark that follows. A red piece with nothing left goes. The text without red is the same."""
    from redmarks import match
    out, i = [], 0
    while True:
        k = t.find("\\del{", i)
        if k < 0: out.append(t[i:]); return "".join(out)
        e = match(t, k + 4)
        body = t[k + 5:e].rstrip()
        nxt = re.match(r"(?:\\chgb?\{\s*)?([.,;:])", t[e + 1:])
        # A red piece that is one mark only, before a green piece that the same mark follows: the old mark
        # is that mark ("\\del{.}\\chg{, at each stop}." would show ". , at each stop.").
        if body in (".", ",", ";", ":") and t.startswith(("\\chg{", "\\chgb{"), e + 1):
            ce = match(t, t.index("{", e + 1))
            if t[ce + 1:ce + 2] == body:
                out.append(t[i:k]); i = e + 1; continue
        if body and body[-1] in ".,;:" and body[-2:-1] != "\\" and nxt and nxt.group(1) == body[-1]:
            body = body[:-1].rstrip()
            out.append(t[i:k] + ("\\del{" + body + "}" if body else ""))
        else:
            out.append(t[i:e + 1])
        i = e + 1

start = {}   # the content of each file at the start of the run
for name in NAMES:
    f = name + ".tex"
    old = subprocess.run(["git", "show", f"{ARXIV}:paper/sections/{f}"], capture_output=True, text=True,
                         cwd=PAPER, check=True).stdout
    cur = (PAPER / "sections" / f).read_text()
    new = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", strip_red(strip_calls(cur)))   # no pile of blank lines
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "old.tex").write_text(old); (Path(tmp) / "new.tex").write_text(new)
        # eqref is safe: else latexdiff comments it out, and the red text loses its equation number.
        ld = subprocess.run(["latexdiff", "--math-markup=whole", "--graphics-markup=none",
                             "--append-safecmd=chg,chgb,eqref", str(Path(tmp) / "old.tex"), str(Path(tmp) / "new.tex")],
                            capture_output=True, text=True, check=True).stdout
    log = []
    s = one_punct(transplant(convert(ld, log), new, log))
    out[f] = (s, old, new, log)
    start[f] = cur

# The removed tables: the new tabular stays clean, the old one follows on a red ground.
for f, label, what in [("results.tex", "tab:gift-eval", "Table 1 of the arXiv version."),
                       ("ablation.tex", "tab:ablation", "Table 2 of the arXiv version."),
                       ("appendix_horizon.tex", "tab:horizon", "Table 3 of the arXiv version.")]:
    s, old, new, log = out[f]
    ta, tb, te = tabular(s, label); na, nb, _ = tabular(new, label); oa, ob, _ = tabular(old, label)
    s = s[:ta] + new[na:nb] + s[tb:]
    ta, tb, te = tabular(s, label)
    s = s[:te] + "\n\n\\deltable{" + what + "}{%\n" + old[oa:ob] + "}\n" + s[te:]
    out[f] = (s, old, new, log)

# The removed figures. latexdiff leaves their two captions as red pieces somewhere in results.tex. The
# tool cuts them and puts the two \delfigure calls (each one a float) before the float that held the
# captions, or at the next paragraph break when no float held them. So the new figures can go anywhere.
s, old, new, log = out["results.tex"]
import re
from redmarks import match as bmatch
_FLOAT = re.compile(r"\\(begin|end)\{(?:figure|table)\*?\}")
def _no_comments(t):
    return re.sub(r"(?m)(?<!\\)%.*$", lambda m: " " * len(m.group(0)), t)   # same positions
def _open_float(t, pos):
    """The start of the line of the float that holds pos, or None."""
    stack = []
    for m in _FLOAT.finditer(_no_comments(t[:pos])):
        if m.group(1) == "begin": stack.append(m.start())
        elif stack: stack.pop()
    return t.rfind("\n", 0, stack[0]) + 1 if stack else None
def _cut(t, k):
    """t without the red piece at k and the white space after it."""
    e = bmatch(t, k + 4) + 1
    while e < len(t) and t[e].isspace(): e += 1
    return t[:k] + t[e:]
_k1 = s.index("\\del{GM-MASE over"); s = _cut(s, _k1)
_k2 = s.index("\\del{GM-CRPS over"); s = _cut(s, _k2)
_at = _open_float(s, min(_k1, _k2))
if _at is None:
    _k = min(_k1, _k2)
    _at = _k if re.search(r"\n[ \t]*\n[ \t]*$", s[:_k]) else (s.find("\n\n", _k) + 2 if s.find("\n\n", _k) >= 0 else len(s))
s = s[:_at] + ("\\delfigure{figures/gm_curves.pdf}{0.62\\linewidth}{GM-MASE over the $97$\n"
     "  configurations at each scored stop: our model (width $320$, $6+6$ layers,\n"
     "  constant learning rate), the Moirai-style model (width $384$, cosine\n"
     "  schedule), and our model with the single contrastive loss.}\n\n"
     "\\delfigure{figures/gm_curves_crps.pdf}{0.62\\linewidth}{GM-CRPS over the $97$\n"
     "  configurations at each scored stop, for the runs of the figure above.}\n\n") + s[_at:]
_where = lambda ref: "below" if s.find(ref) < s.find("\\delfigure{figures/gm_curves.pdf}") else "above"
s = replace_once(s, "Figure~\\ref{fig:gm-curves-crps}", "the second removed figure " + _where("Figure~\\ref{fig:gm-curves-crps}"), "results ref crps")
s = replace_once(s, "Figure~\\ref{fig:gm-curves}", "the first removed figure " + _where("Figure~\\ref{fig:gm-curves}"), "results ref mase")
out["results.tex"] = (s, old, new, log)

s, old, new, log = out["method.tex"]
m = re.search(r"\\del\{The attention of the forecast head during training,.*?predicts patch \$t \+ 1\$\.\}", s, re.S)
assert m, "method: the caption of the attention figure"
s = s[:m.start()] + ("\\delfigure{figures/head_attention.pdf}{0.88\\linewidth}{The attention of\n"
     "  the forecast head during training, for $T_p = 4$. Each row shows the\n"
     "  tokens that its bold token reads. (a) The latent $h_t$ reads\n"
     "  $h_0, \\ldots, h_t$. The head predicts nothing at $h_t$: the latents only\n"
     "  give context to the forecasts. (b) The forecast $f_t$ reads\n"
     "  $h_0, \\ldots, h_t$ and $f_0, \\ldots, f_t$, and its output predicts patch\n"
     "  $t + 1$.}") + s[m.end():]
s = replace_once(s, "  \\label{fig:head-block}\n\\end{figure}\n",
                 "  \\label{fig:head-block}\n\\end{figure}\n\n\\delfigure{figures/head_block_v1.pdf}{\\linewidth}{The previous forecast\n  "
                 "head: a pre-norm transformer of $2$ layers. Its caption is in\n  red in "
                 "Figure~\\ref{fig:head-block}.}\n", "method head figure")
s = replace_once(s, "Figure~\\ref{fig:head-attention}", "the removed figure below", "method ref attention")
out["method.tex"] = (s, old, new, log)

for f in ["ablation.tex", "data.tex"]:
    s, old, new, log = out[f]
    s = replace_once(s, "Section~\\ref{sec:scale-embedding}", "Section~3.3 of the first version", f + " ref")
    out[f] = (s, old, new, log)

# The red marks may only add red: the new text of each file must come back whole once they are taken out.
# A file that fails this stops the run before anything is written.
bad = [f for f, (s, old, new, log) in out.items() if norm2(strip_red(strip_calls(s))) != norm2(new)]
# norm2 drops the comments, and the comments hold the notes of the user (%u) and of the sessions (% c):
# the comment lines outside the red marks must stay the same, in the same order.
def comment_lines(t):
    return [m.strip() for m in re.findall(r"(?m)(?<!\\)%.*$", strip_red(strip_calls(t)))]
bad += [f for f, (s, old, new, log) in out.items() if f not in bad and comment_lines(s) != comment_lines(start[f])]
# \del is empty in the clean build: a red piece inside a paragraph with white space on both sides leaves two
# spaces there, and TeX prints them as a double gap. norm2 does not see it, so it gets its own stop.
def double_gaps(t):
    from redmarks import match
    found, i = [], 0
    while True:
        k = t.find("\\del{", i)
        if k < 0: return found
        e = match(t, k + 4); i = e + 1
        line = t[t.rfind("\n", 0, k) + 1:k]
        if re.search(r"(?<!\\)%", line): continue                       # in a comment
        before, after = t[k - 1:k] or "\n", t[e + 1:e + 2] or "\n"
        if not (before.isspace() and after.isspace()): continue
        if re.search(r"\n[ \t]*\n[ \t]*$", t[:k]) or re.match(r"[ \t]*\n[ \t]*\n", t[e + 1:]): continue   # paragraph edge
        found.append(t[max(0, k - 30):e + 12].replace("\n", " "))
for f, (s, old, new, log) in out.items():
    for g in double_gaps(s):
        print(f"⚠️  {f}: a red piece with a space on both sides (a double gap in the clean PDF): ...{g}...")
        if f not in bad: bad.append(f)
# A red piece inside a green or blue mark, a comment or a formula breaks the build or hides the red: stop.
for f, (s, old, new, log) in out.items():
    for line in log:
        if line.startswith("IN-"):
            print(f"⚠️  {f}: a red piece lands {line[3:].split(' at ')[0].lower()}: {line[:160]}")
            if f not in bad: bad.append(f)
if bad:
    sys.exit(f"STOP: the red marks would change the text of {', '.join(bad)}. Nothing written.")
for f, (s, old, new, log) in out.items():
    cur = (PAPER / "sections" / f).read_text()
    if cur != start[f]:
        # Another editor (a session, the paper view) wrote the file during this run: a write would erase that edit.
        print(f"⚠️  {f}: changed during this run. Nothing written for it. Run again when the file is stable.")
        continue
    if CHECK:
        print(f"{f}: {'unchanged' if s == cur else 'WOULD CHANGE'}")
        if s != cur and "--diff" in sys.argv:
            import difflib
            sys.stdout.writelines(difflib.unified_diff(cur.splitlines(True), s.splitlines(True), f"current/{f}", f"proposed/{f}", n=1))
        continue
    if ONLY is not None and f[:-4] not in ONLY:
        print(f"{f}: skipped (--only)"); continue
    if s != cur:
        (PAPER / "sections" / f).write_text(s)
    print(f"{f}: \\del {s.count(chr(92) + 'del{')}, blocks {s.count('begin{delblock}')}, {'written' if s != cur else 'unchanged'}")
    for line in log:
        if line.startswith(("IN-", "LEFT")): print("   " + line)
