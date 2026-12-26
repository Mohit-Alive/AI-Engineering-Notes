# AI Engineering: Notes

Chapter-by-chapter notes on **AI Engineering** by Chip Huyen. Each chapter ends with a **Quick revision** table and handwritten **revision sheets** in its `revision/` folder, as a print-ready vector PDF and as images.

| # | Chapter | Diagrams | Revision sheets |
|---|---|---|---|
| 1 | [Chapter 1: Introduction to Building AI Applications with Foundation Models](Chapter%201%3A%20Introduction%20to%20Building%20AI%20Applications%20with%20Foundation%20Models/README.md) | AI engineering stack, ML vs AI workflow | 4 pages |
| 2 | [Chapter 2: Understanding Foundation Models](Chapter%202%3A%20Understanding%20Foundation%20Models/README.md) | Seq2seq vs attention, transformer, post-training, sampling | 5 pages |
| 3 | [Chapter 3: Evaluation Methodology](Chapter%203%3A%20Evaluation%20Methodology/README.md) | Evaluation methods, language-model metrics, AI as a judge, comparative evaluation | 5 pages |
| 4 | [Chapter 4: Evaluate AI Systems](Chapter%204%3A%20Evaluate%20AI%20Systems/README.md) | Evaluation criteria, factual consistency, model selection, evaluation pipeline | 5 pages |
| 5 | [Chapter 5: Prompt Engineering](Chapter%205%3A%20Prompt%20Engineering/README.md) | Anatomy of a prompt, task decomposition, prompt attacks, defenses | 5 pages |

## Diagrams

Diagrams are drawn as HTML in `diagrams/src/` and printed to PNG with [PaperDraw](https://github.com/xzx34/PaperDraw)'s renderer and fonts. PaperDraw is not included in this repo. To re-render, clone it into `tools/` first:

```bash
git clone https://github.com/xzx34/PaperDraw tools/PaperDraw
python3 -m venv tools/PaperDraw/.venv && tools/PaperDraw/.venv/bin/pip install pymupdf fonttools pillow
diagrams/render.sh        # diagrams in the notes
diagrams/hand/render.sh   # handwritten revision sheets
```
