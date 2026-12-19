# AI Engineering: Notes

Chapter-by-chapter notes on **AI Engineering** by Chip Huyen, written from a video walkthrough of the book (transcripts in this folder) and checked against the book. Each chapter ends with a **Corrections to the video** table and a **Quick revision** table.

| # | Chapter | Diagrams |
|---|---|---|
| 1 | [Introduction to Building AI Applications with Foundation Models](01-Introduction-to-Building-AI-Apps.md) | AI engineering stack, ML vs AI workflow |
| 2 | [Understanding Foundation Models](02-Understanding-Foundation-Models.md) | Seq2seq vs attention, transformer, post-training, sampling |

## Diagrams

Diagrams are drawn as HTML in `diagrams/src/` and printed to PNG with [PaperDraw](https://github.com/xzx34/PaperDraw)'s renderer (`tools/PaperDraw/scripts/printpage.py`, Chromium), its Lexend and Roboto Serif fonts, and its style rules. To re-render after editing a source file:

```bash
diagrams/render.sh
```
