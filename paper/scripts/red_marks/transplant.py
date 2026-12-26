"""Insert the red marks of a converted latexdiff file (redmarks.convert) into the current source, which stays
unchanged otherwise: its comments, its spacing and its green marks. Usage: transplant.py <old> <new> <ldiff out> <dest> names"""
import re, sys, difflib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from redmarks import convert, match

BLOCK = re.compile(r"%\n\\begin\{delblock\}\n.*?\n\\end\{delblock\}\n", re.S)
FORM = "%\n{}\n"
MBLOCK = re.compile(r"\n?\\begin\{delblock\}\n.*?\n\\end\{delblock\}\n?", re.S)   # a block in the converted latexdiff text          # the form of a removed block in the source: the % keeps the line end out of the text

def comment_spans(t):
    """[start, end) of each comment: an unescaped % to the end of its line."""
    spans, i = [], 0
    while i < len(t):
        if t[i] == "\\": i += 2; continue
        if t[i] == "%":
            k = t.find("\n", i); k = len(t) if k < 0 else k
            spans.append((i, k)); i = k; continue
        i += 1
    return spans

def compress(t):
    """The non-blank characters outside comments, and their indices in t."""
    inside = [False] * len(t)
    for a, b in comment_spans(t):
        for k in range(a, b): inside[k] = True
    idx = [k for k, c in enumerate(t) if not c.isspace() and not inside[k]]
    return "".join(t[k] for k in idx), idx

def segments(m):
    """(plain text, [(offset in plain, red text, kind)]) of a converted file. kind: del or block."""
    reds, plain, i = [], [], 0
    pos = 0
    while i < len(m):
        b = MBLOCK.match(m, i) if m[i] in "\n\\" else None
        if b and "\\begin{delblock}" in m[i:i+20]:
            reds.append((pos, b.group(0).strip("\n"), "block")); i = b.end(); continue
        if m.startswith("\\del{", i):
            j = match(m, i + 4); reds.append((pos, m[i:j+1], "del")); i = j + 1; continue
        plain.append(m[i]); pos += 1; i += 1
    return "".join(plain), reds

def chg_spans(t):
    """[start, end] of the content of each green (\\chg) and blue (\\chgb) mark. A red piece in one of
    them nests two soul marks, which breaks the build: apply_red.py stops on it."""
    spans = []
    for mm in re.finditer(r"\\chgb?\{", t):
        spans.append((mm.end(), match(t, mm.end() - 1)))
    return spans

def transplant(m, n, log):
    plain, reds = segments(m)
    pc, pidx = compress(plain)
    nc, nidx = compress(n)
    sm = difflib.SequenceMatcher(None, pc, nc, autojunk=False)
    to_n = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size): to_n[a + k] = b + k
    # Group the red pieces by anchor: the last character of the plain text before them.
    import bisect
    groups = []
    for off, text, kind in reds:
        k = bisect.bisect_left(pidx, off) - 1          # last compressed char before off
        while k >= 0 and k not in to_n: k -= 1
        anchor = nidx[to_n[k]] + 1 if k >= 0 else 0
        before = plain[pidx[k] + 1:off] if k >= 0 else plain[:off]
        if groups and groups[-1]["anchor"] == anchor and groups[-1]["end"] == off:
            g = groups[-1]
        else:
            g = {"anchor": anchor, "items": [], "start_ws": before, "end": off}
            groups.append(g)
        g["items"].append((text, kind, before if g["items"] else ""))
        g["end"] = off
    inserts = []
    prefixed = set()   # the places that already got the blank line after their comments
    cs, chg = comment_spans(n), chg_spans(n)
    for g in groups:
        pos = g["anchor"]
        # The white space after the anchor, with the whole comment lines in it: a red piece goes after
        # the comments that follow its anchor, never into the first one.
        ws = re.match(r"\s*(?:%[^\n]*\n\s*)*", n[pos:]).group(0)
        block_start = "\n\n" in g["start_ws"] and "\n\n" in ws
        body = ""
        for idx, (text, kind, between) in enumerate(g["items"]):
            piece = FORM.format(text) if kind == "block" else text
            if idx and block_start and "\n\n" in between:
                body += "\n\n"                       # a new red paragraph, in vertical mode
            body += piece
        if block_start:
            # After the comment lines too: a comment (a note of the user) keeps its place before the red.
            after_comment = re.search(r"(?m)^%", ws) is not None
            pos = pos + (len(ws) if after_comment else ws.index("\n\n") + 2)
            # A blank line between the comments and the red: the next run then finds the same layout.
            # Only the first red block at a place gets it: two blocks after the same comments would
            # else get two blank lines between them, and the next run only one.
            need = after_comment and not ws.endswith("\n\n") and pos not in prefixed
            if need: prefixed.add(pos)
            ins = ("\n" if need else "") + body + "\n\n"
        else:
            if "\n\n" not in ws:
                # After the space, glued to the next word: the text without red then keeps one space.
                # Never a space on both sides: \\del is empty in the clean build, so the two spaces
                # around it print as a double gap. In the marked build, \\del has its own small gap.
                pos = pos + len(ws)          # after the space: the text after a removed block starts a line
            ins = body
        if any(a <= pos <= b for a, b in cs): log.append(f"IN-COMMENT at {pos}: {n[max(0,pos-40):pos]!r}")
        if any(a <= pos <= b for a, b in chg): log.append(f"IN-CHG at {pos}: {n[max(0,pos-50):pos]!r}")
        line_start = n.rfind("\n\n", 0, pos)
        dollars = len(re.findall(r"(?<!\\)\$", n[line_start + 1:pos]))
        if dollars % 2: log.append(f"IN-MATH at {pos}: {n[max(0,pos-50):pos]!r}")
        inserts.append((pos, ins))
    out, last = [], 0
    for pos, ins in sorted(inserts, key=lambda x: x[0]):
        out.append(n[last:pos]); out.append(ins); last = pos
    out.append(n[last:])
    return "".join(out)

def strip_red(t):
    t = BLOCK.sub("", t)
    out, i = [], 0
    while True:
        k = t.find("\\del{", i)
        if k < 0: out.append(t[i:]); break
        out.append(t[i:k]); i = match(t, k + 4) + 1
    return "".join(out)

def norm2(t):
    t = re.sub(r"(?m)(?<!\\)%.*$", "", t)
    t = re.sub(r"[ \t]+", " ", t); t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{2,}", "\n\n", t); t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    return re.sub(r" +", " ", t).strip()

if __name__ == "__main__":
    old, new, ldo, dest = map(Path, sys.argv[1:5])
    dest.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[5:]:
        log = []
        m = convert((ldo / name).read_text(), log)
        n = (new / name).read_text()
        r = transplant(m, n, log)
        (dest / name).write_text(r)
        same = norm2(strip_red(r)) == norm2(n)
        exact = strip_red(r).replace("\n\n\n\n", "\n\n") == n
        print(f"== {name}: \\del {r.count(chr(92)+'del{')}, blocks {r.count('begin{delblock}')}, "
              f"same text without red: {same}, comments kept: {len(comment_spans(r)) == len(comment_spans(n))}")
        for line in log:
            if not line.startswith("ADD-NOT-GREEN"): print("   " + line)
