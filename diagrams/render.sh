#!/usr/bin/env bash
# Re-render every diagram: diagrams/src/chN-*.html -> "Chapter N: .../diagrams/chN-*.png"
# Uses PaperDraw's printpage.py + Chromium (see README for setup).
set -e
cd "$(dirname "$0")/.."
for f in diagrams/src/*.html; do
  name=$(basename "$f" .html)
  n=${name#ch}; n=${n%%-*}
  out=$(ls -d "Chapter $n:"*/ | head -1)diagrams
  mkdir -p "$out"
  tools/PaperDraw/.venv/bin/python tools/PaperDraw/scripts/printpage.py "$f" "diagrams/src/$name.pdf" --scale 2.5 >/dev/null
  mv "diagrams/src/$name.png" "$out/$name.png"
  rm -f "diagrams/src/$name.pdf"
  echo "$out/$name.png"
done
