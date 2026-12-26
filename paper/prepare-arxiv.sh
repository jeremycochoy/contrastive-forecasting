#!/usr/bin/env bash
# Build a clean arXiv submission tarball for the paper.
#
# What it does:
#   1. Stages every file referenced by main.tex into ./arxiv_build/
#      (main.tex, sections/, the figures that the paper includes,
#      neurips_2024.sty, references.bib). An old figure of figures/ stays out.
#   2. Runs latexmk to generate main.bbl, then drops references.bib so
#      arXiv uses the precompiled bibliography (per arXiv submission FAQ).
#      Then strips the comments of the .tex files: the source on arXiv is
#      public. A % that ends a line of text stays, since it eats the newline.
#   3. Appends the arXiv "4 passes" \typeout hint after \end{document} so
#      cross-references resolve on arXiv's build farm.
#   4. Removes intermediate LaTeX artifacts and the rendered PDF.
#   5. Re-extracts the staged tree into a fresh temporary directory and
#      runs pdflatex three times to confirm the package compiles cleanly
#      from scratch (catches missing figures, stale .aux references, etc.).
#      Its text (pdftotext) must be the text of the build with the comments.
#   6. Packages the staged tree as ./arxiv_submission.tar.gz and copies
#      the verification PDF to ./main.pdf next to it, so the user can
#      preview the exact PDF that the tarball will produce on arXiv.
#
# Outputs (both in paper/):
#   - arxiv_submission.tar.gz: ready to upload to arXiv
#   - main.pdf: locally-rendered preview matching the tarball
#
# Usage: ./prepare-arxiv.sh

set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${PAPER_DIR}/arxiv_build"
TARBALL="${PAPER_DIR}/arxiv_submission.tar.gz"
PDF_OUT="${PAPER_DIR}/main.pdf"
MAIN=main

log() { printf '\n=== %s ===\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

command -v latexmk  >/dev/null || die "latexmk not found in PATH"
command -v pdflatex >/dev/null || die "pdflatex not found in PATH"
command -v python3  >/dev/null || die "python3 not found in PATH"
command -v tar      >/dev/null || die "tar not found in PATH"
command -v pdftotext >/dev/null || die "pdftotext not found in PATH (poppler)"

log "Cleaning previous build outputs"
rm -rf "$BUILD_DIR" "$TARBALL" "$PDF_OUT"

log "Staging files into $BUILD_DIR"
mkdir -p "$BUILD_DIR/sections" "$BUILD_DIR/figures"
cp "$PAPER_DIR/$MAIN.tex"        "$BUILD_DIR/"
cp "$PAPER_DIR/neurips_2024.sty" "$BUILD_DIR/"
cp "$PAPER_DIR/references.bib"   "$BUILD_DIR/"
cp "$PAPER_DIR/sections/"*.tex   "$BUILD_DIR/sections/"
# Only the figures that the paper includes.
python3 - "$PAPER_DIR" "$BUILD_DIR" <<'PY'
import pathlib, re, shutil, sys
src, dst = map(pathlib.Path, sys.argv[1:])
tex = [src / "main.tex", *sorted((src / "sections").glob("*.tex"))]
live = "\n".join(re.sub(r"(?<!\\)%.*", "", p.read_text()) for p in tex)
names = sorted(set(re.findall(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", live)))
if not names:
    sys.exit("no \\includegraphics found")
for name in names:
    if not name.startswith("figures/") or not pathlib.Path(name).suffix:
        sys.exit(f"{name}: expected figures/<file>.<extension>")
    if not (src / name).is_file():
        sys.exit(f"{name}: missing")
    shutil.copy2(src / name, dst / name)
print(f"{len(names)} figures staged")
PY

log "Compiling once with latexmk to generate $MAIN.bbl"
(
  cd "$BUILD_DIR"
  latexmk -pdf -interaction=nonstopmode -halt-on-error "$MAIN.tex" \
    >latexmk.log 2>&1 || { tail -40 latexmk.log; die "latexmk failed"; }
)
[ -s "$BUILD_DIR/$MAIN.bbl" ] || die "$MAIN.bbl was not generated"
WORK="$(mktemp -d -t arxiv-prep.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
pdftotext "$BUILD_DIR/$MAIN.pdf" "$WORK/reference.txt"

log "Stripping the comments (the source on arXiv is public)"
python3 - "$BUILD_DIR" <<'PY'
import pathlib, sys
build = pathlib.Path(sys.argv[1])
files = [build / "main.tex", *sorted((build / "sections").glob("*.tex"))]
dropped = cut_n = 0
for f in files:
    out = []
    for line in f.read_text().split("\n"):
        k, cut = 0, None
        while k < len(line):
            if line[k] == "\\":
                k += 2
                continue
            if line[k] == "%":
                cut = k
                break
            k += 1
        if cut is None:
            out.append(line)
        elif not line[:cut].strip():
            dropped += 1                  # a comment line gives no token: drop it
        else:
            out.append(line[:cut + 1])    # keep the %: it still eats the end of the line
            cut_n += 1
    f.write_text("\n".join(out))
print(f"{dropped} comment lines dropped, {cut_n} end-of-line comments cut, in {len(files)} files")
PY

log "Dropping references.bib (arXiv uses the precompiled .bbl)"
rm -f "$BUILD_DIR/references.bib"

log "Appending arXiv 4-pass typeout hint"
python3 - "$BUILD_DIR/$MAIN.tex" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
src = path.read_text()
hint = r"\typeout{get arXiv to do 4 passes: Label(s) may have changed. Rerun}"
marker = r"\end{document}"
if hint in src:
    sys.exit(0)
idx = src.rfind(marker)
if idx < 0:
    sys.exit(r"could not find \end{document} in main.tex")
end = idx + len(marker)
path.write_text(src[:end] + "\n" + hint + src[end:])
PY

log "Removing LaTeX intermediates and rendered PDF"
(
  cd "$BUILD_DIR"
  rm -f ./*.aux ./*.log ./*.out ./*.blg ./*.fls ./*.fdb_latexmk ./*.pdf \
        ./sections/*.aux latexmk.log
)

log "Final staged tree"
( cd "$BUILD_DIR" && find . -type f | LC_ALL=C sort )

log "Verifying the staged tree compiles in a clean temp dir"
TMP="$WORK/verify"
mkdir -p "$TMP"
cp -R "$BUILD_DIR/." "$TMP/"
(
  cd "$TMP"
  for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error "$MAIN.tex" \
      >"pass$pass.log" 2>&1 \
      || { tail -40 "pass$pass.log"; die "pdflatex pass $pass failed"; }
  done
)
[ -s "$TMP/$MAIN.pdf" ] || die "verification PDF not produced"
pdftotext "$TMP/$MAIN.pdf" "$WORK/verify.txt"
cmp -s "$WORK/reference.txt" "$WORK/verify.txt" || {
  diff "$WORK/reference.txt" "$WORK/verify.txt" | head -20 || true
  die "the text of the arXiv build is not the text of the build with the comments"; }
log "The arXiv build has the same text as the build with the comments"
pdf_kb=$(( $(wc -c <"$TMP/$MAIN.pdf") / 1024 ))
log "Verification PDF built: ${pdf_kb} KB"
[ "$pdf_kb" -gt 500 ] || die "verification PDF is suspiciously small (${pdf_kb} KB) — figures missing?"

log "Saving preview PDF to $PDF_OUT"
cp "$TMP/$MAIN.pdf" "$PDF_OUT"

log "Building $TARBALL"
( cd "$BUILD_DIR" && tar -czf "$TARBALL" . )

log "Done"
ls -lh "$TARBALL" "$PDF_OUT"
echo
echo "Tarball contents:"
tar -tzf "$TARBALL" | LC_ALL=C sort
