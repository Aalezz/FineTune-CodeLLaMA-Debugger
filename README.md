# Fine-tuning Code Llama 7B to fix Python bugs

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/FineTune-CodeLLaMA-Debugger/blob/main/colab.ipynb)

Fine-tunes [Code Llama 7B Instruct](https://huggingface.co/codellama/CodeLlama-7b-Instruct-hf) with QLoRA on real Python bug fixes, on a free Colab GPU, and compares it with the original model on 20 fixes that neither has seen.

## Results

| On the 20 held-out fixes | Exact fixes | BLEU | Returned the buggy code unchanged |
|---|---|---|---|
| Code Llama 7B Instruct, original | 0 of 20 | 88.6 | 7 of 20 |
| Code Llama 7B Instruct + QLoRA | 0 of 20 | 89.2 | 13 of 20 |
| Doing nothing | 0 of 20 | 93.7 | 20 of 20 |

**Fine-tuning did not help.** The numbers are saved in [`results.json`](results.json).

- The small gain in BLEU is misleading. The model learned that the answer looks almost the same as the question, so it copies the buggy code more often. The last column was added to catch exactly that.
- Validation loss was lowest after the first of four epochs and rose from 0.19 to 0.31, so more training on this data makes it worse.
- 60 examples are far too few to teach a 7-billion-parameter model to repair code. The next step would be thousands of examples, and a test that runs the code instead of comparing text.

The same data gave a different picture with a [small model, CodeT5](https://github.com/Aalezz/ine-Tuning-CodeT5-for-Python-Bug-Fixing-with-LoRA-and-Prompt-Tuning): fine-tuning helped it a lot, because it did not know the task at all, but it does not fix bugs either.

## Run it

Open the notebook in Colab with the button above, choose a **T4 GPU** and then **Runtime → Run all**. Or on your own GPU:

```bash
pip install -r requirements.txt
python finetune.py
```

## How it works

- **QLoRA** loads the model in 4 bits, so 7 billion parameters fit in 15 GB, and trains small added matrices only.
- **Split.** 60 examples for training, 8 for choosing the best epoch and 20 for the test. Twelve longer examples were left out because they do not fit the 1,536-token limit.
- **Test.** `pytest` runs the whole script on a tiny random model, with no download or GPU.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io)
