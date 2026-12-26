# AI Engineering: Notes

Chapter-by-chapter notes on **AI Engineering** by Chip Huyen. Each chapter ends with a **Quick revision** table and handwritten **revision sheets** in its `revision/` folder, as a print-ready vector PDF and as images.

| # | Chapter | Diagrams | Revision sheets |
|---|---|---|---|
| 1 | [Chapter 1: Introduction to Building AI Applications with Foundation Models](Chapter%201%3A%20Introduction%20to%20Building%20AI%20Applications%20with%20Foundation%20Models/README.md) | AI engineering stack, ML vs AI workflow | 2 pages |
| 2 | [Chapter 2: Understanding Foundation Models](Chapter%202%3A%20Understanding%20Foundation%20Models/README.md) | Seq2seq vs attention, transformer, post-training, sampling | 3 pages |

## Diagrams

Diagrams are drawn as HTML in `diagrams/src/` and printed to PNG with [PaperDraw](https://github.com/xzx34/PaperDraw)'s renderer and fonts. PaperDraw is not included in this repo. To re-render, clone it into `tools/` first:

```bash
git clone https://github.com/xzx34/PaperDraw tools/PaperDraw
python3 -m venv tools/PaperDraw/.venv && tools/PaperDraw/.venv/bin/pip install pymupdf fonttools pillow
diagrams/render.sh        # diagrams in the notes
diagrams/hand/render.sh   # handwritten revision sheets
```
