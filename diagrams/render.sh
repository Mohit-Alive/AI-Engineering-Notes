#!/usr/bin/env bash
# Re-render every diagram: diagrams/src/*.html -> diagrams/*.png (uses PaperDraw's printpage.py + Chromium)
set -e
cd "$(dirname "$0")/.."
for f in diagrams/src/*.html; do
  name=$(basename "$f" .html)
  tools/PaperDraw/.venv/bin/python tools/PaperDraw/scripts/printpage.py "$f" "diagrams/src/$name.pdf" --scale 2.5 >/dev/null
  mv "diagrams/src/$name.png" "diagrams/$name.png"
  rm -f "diagrams/src/$name.pdf"
  echo "diagrams/$name.png"
done
