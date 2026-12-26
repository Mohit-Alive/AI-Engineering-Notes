#!/usr/bin/env bash
# Render the handwritten revision sheets:
#   diagrams/hand/src/chN-pM.html -> "Chapter N: .../revision/chN-page-M.png" (300 dpi)
#   and one vector, print-ready PDF per chapter: "Chapter N: .../revision/chN-revision-sheets.pdf"
# Uses PaperDraw's printpage.py + Chromium (see README for setup).
set -e
cd "$(dirname "$0")/../.."
PY=tools/PaperDraw/.venv/bin/python
tmp=$(mktemp -d)
for f in diagrams/hand/src/*.html; do
  name=$(basename "$f" .html); n=${name#ch}; n=${n%%-*}; m=${name##*-p}
  $PY tools/PaperDraw/scripts/printpage.py "$f" "$tmp/ch$n-page-$m.pdf" --fonts diagrams/hand/fonts --scale 4.1667 >/dev/null
done
for chdir in Chapter\ *:*/; do
  n=$(echo "$chdir" | sed -E 's/^Chapter ([0-9]+):.*/\1/')
  ls "$tmp"/ch$n-page-*.pdf >/dev/null 2>&1 || continue
  out="${chdir}revision"; mkdir -p "$out"
  rm -f "$out"/ch$n-page-*.png
  for png in "$tmp"/ch$n-page-*.png; do mv "$png" "$out/"; done
  $PY - "$out/ch$n-revision-sheets.pdf" "$n" $(ls "$tmp"/ch$n-page-*.pdf | sort -V) <<'PYEOF'
import sys, pymupdf
out, n, pages = sys.argv[1], sys.argv[2], sys.argv[3:]
doc = pymupdf.open()
for p in pages:
    with pymupdf.open(p) as d: doc.insert_pdf(d)
doc.set_metadata({"title": f"AI Engineering, Chapter {n}: revision sheets", "author": "", "subject": "Notes on AI Engineering by Chip Huyen"})
doc.save(out, garbage=4, deflate=True)
print(f"{out}  ({len(pages)} pages)")
PYEOF
done
rm -rf "$tmp"
