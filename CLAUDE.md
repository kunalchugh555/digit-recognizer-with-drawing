1# CLAUDE.md

Instructions for future Claude Code sessions working on this repository.

## Project structure file — MANDATORY

### 1. Update project_structure.txt — MANDATORY
**Before starting any prompt:** Read `project_structure.txt` to understand the current state of the repo.
**After completing any prompt that changes files:** Update `project_structure.txt` to reflect all changes — new files, removed files, updated file descriptions, and any new or changed design decisions.

## Project overview

A standalone desktop app that recognizes hand-drawn digits. A small PyTorch CNN is trained on MNIST (`train.py` → `model.pth`), and a Tkinter GUI (`app.py`) lets the user draw a digit and get a prediction. The non-trivial part is `inference.py`, which preprocesses the raw drawing to match MNIST's format before inference. No web frameworks — it is a desktop app.

## How to run

- **Train (once):** `python train.py` — downloads MNIST into `./data/`, trains 5 epochs, saves `model.pth`.
- **App:** `python app.py` — launches the Tkinter GUI. Requires `model.pth` to exist first.

## Code style preferences

- Clear over clever. This is a learning project; readability beats brevity.
- Comment the non-obvious bits — explain *why*, not *what*. Assume the reader knows Python but not deep learning.
- Type hints where they add clarity, not everywhere for its own sake.
- No over-engineering: one module, one responsibility (`model.py`, `train.py`, `inference.py`, `app.py`).
- No dead code, no leftover `print` debugging, no commented-out blocks.

## Testing approach

No formal test suite — this is a learning project. After making changes, do a quick smoke test:
1. Run training for 1 epoch (temporarily lower `EPOCHS` in `train.py`) and confirm it completes.
2. Launch `app.py`, draw a digit, click Submit, confirm a prediction appears.

## Gotchas

- The model expects a normalized tensor of shape `[1, 1, 28, 28]`, dtype float32.
- Preprocessing in `inference.py` MUST match training-time normalization (`mean=0.1307`, `std=0.3081`). A mismatch silently wrecks accuracy.
- `model.pth` is **not** committed. The user must run `train.py` first; `app.py` errors out clearly if it is missing.
- Always run inference with `model.eval()` and `torch.no_grad()` — never `model.train()`.
- If accuracy on hand-drawn digits feels bad, the fix is almost always in the preprocessing pipeline, not the model.
