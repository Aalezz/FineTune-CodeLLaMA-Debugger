# First experiments with fine-tuning for Python code

**Learning project from May 2025, no longer maintained.** For the current work, with a real data set and a separate test set, see [Fine-tuning CodeT5 for Python bug fixing](https://github.com/Aalezz/ine-Tuning-CodeT5-for-Python-Bug-Fixing-with-LoRA-and-Prompt-Tuning).

The repository is named after Code LLaMA because that was the plan. The scripts here use much smaller models, to learn the Hugging Face training tools on an ordinary computer:

| Script | What it does |
|---|---|
| `scripts/train.py` | Trains GPT-2 on pairs of buggy and fixed code |
| `scripts/train_debugging.py` | Trains T5-small on the four examples in `bug_fix_dataset.json` |
| `scripts/prepare_bugsinpy.py`, `scripts/prepare_dataset.py` | Prepare training pairs |
| `scripts/test_model.py` | Asks the trained model for a fix |

There are no results to report. Four examples are enough to check that training runs, not to teach a model to fix bugs. Some paths in the scripts point to the original computer and need changing before use.

Alezz Aldumaini · Bahçeşehir University
