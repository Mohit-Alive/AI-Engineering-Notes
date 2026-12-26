# AI Engineering: Notes

Chapter-by-chapter notes on **AI Engineering** by Chip Huyen. Each chapter has:

- **Notes** (`README.md`) with tables, diagrams and a **Quick revision** table
- **Handwritten detailed notes** (`detailed-notes/`): every topic in simple language, with examples, drawings, a glossary and self-check questions
- **Handwritten revision sheets** (`revision/`): a dense summary for quick revision

The handwritten notes are print-ready vector PDFs, so they stay sharp at any zoom.

| # | Chapter | Diagrams | Detailed notes | Revision sheets |
|---|---|---|---|---|
| 1 | [Chapter 1: Introduction to Building AI Applications with Foundation Models](Chapter%201%3A%20Introduction%20to%20Building%20AI%20Applications%20with%20Foundation%20Models/README.md) | AI engineering stack, ML vs AI workflow | [23 pages](Chapter%201%3A%20Introduction%20to%20Building%20AI%20Applications%20with%20Foundation%20Models/detailed-notes/ch1-detailed-notes.pdf) | [4 pages](Chapter%201%3A%20Introduction%20to%20Building%20AI%20Applications%20with%20Foundation%20Models/revision/ch1-revision-sheets.pdf) |
| 2 | [Chapter 2: Understanding Foundation Models](Chapter%202%3A%20Understanding%20Foundation%20Models/README.md) | Seq2seq vs attention, transformer, post-training, sampling | [26 pages](Chapter%202%3A%20Understanding%20Foundation%20Models/detailed-notes/ch2-detailed-notes.pdf) | [5 pages](Chapter%202%3A%20Understanding%20Foundation%20Models/revision/ch2-revision-sheets.pdf) |
| 3 | [Chapter 3: Evaluation Methodology](Chapter%203%3A%20Evaluation%20Methodology/README.md) | Evaluation methods, language-model metrics, AI as a judge, comparative evaluation | [20 pages](Chapter%203%3A%20Evaluation%20Methodology/detailed-notes/ch3-detailed-notes.pdf) | [5 pages](Chapter%203%3A%20Evaluation%20Methodology/revision/ch3-revision-sheets.pdf) |
| 4 | [Chapter 4: Evaluate AI Systems](Chapter%204%3A%20Evaluate%20AI%20Systems/README.md) | Evaluation criteria, factual consistency, model selection, evaluation pipeline | [27 pages](Chapter%204%3A%20Evaluate%20AI%20Systems/detailed-notes/ch4-detailed-notes.pdf) | [5 pages](Chapter%204%3A%20Evaluate%20AI%20Systems/revision/ch4-revision-sheets.pdf) |
| 5 | [Chapter 5: Prompt Engineering](Chapter%205%3A%20Prompt%20Engineering/README.md) | Anatomy of a prompt, task decomposition, prompt attacks, defenses | [21 pages](Chapter%205%3A%20Prompt%20Engineering/detailed-notes/ch5-detailed-notes.pdf) | [5 pages](Chapter%205%3A%20Prompt%20Engineering/revision/ch5-revision-sheets.pdf) |

## Diagrams

Diagrams are drawn as HTML in `diagrams/src/` and printed to PNG with [PaperDraw](https://github.com/xzx34/PaperDraw)'s renderer and fonts. PaperDraw is not included in this repo. To re-render, clone it into `tools/` first:

```bash
git clone https://github.com/xzx34/PaperDraw tools/PaperDraw
python3 -m venv tools/PaperDraw/.venv && tools/PaperDraw/.venv/bin/pip install pymupdf fonttools pillow
diagrams/render.sh        # diagrams in the notes
diagrams/hand/render.sh   # handwritten revision sheets
diagrams/detailed/render.sh   # handwritten detailed notes
```
