# Fine-tuning Code Llama 7B to fix Python bugs

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/FineTune-CodeLLaMA-Debugger/blob/main/colab.ipynb)

Fine-tunes [Code Llama 7B Instruct](https://huggingface.co/codellama/CodeLlama-7b-Instruct-hf) with QLoRA on 70 real Python bug fixes, on a free Colab GPU, and compares it with the original model on 20 fixes that neither has seen.

## Results

Not measured yet. Run the notebook to produce `results.json`.

## Run it

Open the notebook in Colab with the button above, choose a **T4 GPU** and then **Runtime → Run all**. Or on your own GPU:

```bash
pip install -r requirements.txt
python finetune.py
```

## How it works

- **QLoRA** loads the model in 4 bits, so 7 billion parameters fit in 15 GB, and trains small added matrices only.
- **Split.** 70 examples for training, 10 for choosing the best epoch and 20 for the test.
- **Test.** `pytest` runs the whole script on a tiny random model, with no download or GPU.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io)
