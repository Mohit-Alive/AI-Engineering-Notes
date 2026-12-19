# AI Engineering: Notes

Chapter-by-chapter notes on **AI Engineering** by Chip Huyen. Each chapter ends with a **Quick revision** table.

| # | Chapter | Diagrams |
|---|---|---|
| 1 | [Introduction to Building AI Applications with Foundation Models](01-Introduction-to-Building-AI-Apps.md) | AI engineering stack, ML vs AI workflow |
| 2 | [Understanding Foundation Models](02-Understanding-Foundation-Models.md) | Seq2seq vs attention, transformer, post-training, sampling |

## Diagrams

Diagrams are drawn as HTML in `diagrams/src/` and printed to PNG with [PaperDraw](https://github.com/xzx34/PaperDraw)'s renderer and fonts. PaperDraw is not included in this repo. To re-render, clone it into `tools/` first:

```bash
git clone https://github.com/xzx34/PaperDraw tools/PaperDraw
python3 -m venv tools/PaperDraw/.venv && tools/PaperDraw/.venv/bin/pip install pymupdf fonttools pillow
diagrams/render.sh
```
