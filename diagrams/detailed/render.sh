#!/usr/bin/env bash
# Render the handwritten detailed notes:
#   diagrams/detailed/src/chN-pM.html -> one vector, print-ready PDF per chapter:
#   "Chapter N: .../detailed-notes/chN-detailed-notes.pdf"
# Same look as the revision sheets (diagrams/hand/hand.css, sketch.js, fonts).
# Uses PaperDraw's printpage.py + Chromium (see README for setup).
set -e
cd "$(dirname "$0")/../.."
PY=tools/PaperDraw/.venv/bin/python
tmp=$(mktemp -d)
# A page is good when it is 1 page, has no raster images, and sketch.js drew its layer
# (the red margin line is there). Headless Chrome occasionally prints too early: retry.
check() { $PY - "$1" <<'PYEOF'
import sys, pymupdf
d = pymupdf.open(sys.argv[1]); p = d[0]
margin = any(abs(g["rect"].x0 - 36.5) < 1.5 and g["rect"].height > 500 and g.get("color") and g["color"][0] > .7 for g in p.get_drawings())
sys.exit(0 if len(d) == 1 and not p.get_images() and margin else 1)
PYEOF
}
only=${1:-}   # optional: a chapter number, to render just that chapter
for f in diagrams/detailed/src/ch${only}*.html; do
  name=$(basename "$f" .html); n=${name#ch}; n=${n%%-*}; m=${name##*-p}
  for try in 1 2 3 4 5; do
    $PY tools/PaperDraw/scripts/printpage.py "$f" "$tmp/ch$n-page-$m.pdf" --fonts diagrams/hand/fonts --scale 1 >/dev/null
    check "$tmp/ch$n-page-$m.pdf" && break
    [ $try = 5 ] && { echo "FAILED: $f (overflow, raster image or missing drawn layer)"; exit 1; }
    echo "retry $f"
  done
done
for chdir in Chapter\ *:*/; do
  n=$(echo "$chdir" | sed -E 's/^Chapter ([0-9]+):.*/\1/')
  ls "$tmp"/ch$n-page-*.pdf >/dev/null 2>&1 || continue
  out="${chdir}detailed-notes"; mkdir -p "$out"
  $PY - "$out/ch$n-detailed-notes.pdf" "$n" $(ls "$tmp"/ch$n-page-*.pdf | sort -V) <<'PYEOF'
import sys, pymupdf
out, n, pages = sys.argv[1], sys.argv[2], sys.argv[3:]
doc = pymupdf.open()
for p in pages:
    with pymupdf.open(p) as d: doc.insert_pdf(d)
doc.set_metadata({"title": f"AI Engineering, Chapter {n}: detailed notes", "author": "", "subject": "Notes on AI Engineering by Chip Huyen"})
doc.save(out, garbage=4, deflate=True)
print(f"{out}  ({len(pages)} pages)")
PYEOF
done
rm -rf "$tmp"
