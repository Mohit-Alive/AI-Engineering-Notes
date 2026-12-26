#!/usr/bin/env bash
# Render the handwritten revision sheets: diagrams/hand/src/chN-pM.html -> "Chapter N: .../revision/chN-page-M.png"
# Uses PaperDraw's printpage.py + Chromium (see README for setup). Pass page names to render only those, e.g. ch1-p1.
set -e
cd "$(dirname "$0")/../.."
pages=("$@"); [ ${#pages[@]} -eq 0 ] && pages=($(ls diagrams/hand/src/*.html | xargs -n1 basename | sed 's/\.html$//'))
for name in "${pages[@]}"; do
  n=${name#ch}; n=${n%%-*}; m=${name##*-p}
  out=$(ls -d "Chapter $n:"*/ | head -1)revision
  mkdir -p "$out"
  pdf="diagrams/hand/src/$name.pdf"
  msg=$(tools/PaperDraw/.venv/bin/python tools/PaperDraw/scripts/printpage.py "diagrams/hand/src/$name.html" "$pdf" --fonts diagrams/hand/fonts --scale 2.5)
  mv "diagrams/hand/src/$name.png" "$out/ch$n-page-$m.png"
  rm -f "$pdf"
  echo "$out/ch$n-page-$m.png  ${msg#*.png}"
done
