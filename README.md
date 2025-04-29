# Fine-Tuning CodeLLaMA for Context-Aware Code Generation and Debugging in Python

## Overview
This project focuses on fine-tuning a Code LLaMA model to enhance its capabilities in two key areas:

1. **Context-Aware Code Generation:** Generate Python code from natural language prompts.
2. **Bug Detection and Debugging:** Automatically identify and fix bugs in provided Python code snippets.

## Dataset Used
### Code Generation Dataset
- Public datasets such as **CodeSearchNet**, **HumanEval**, and **HuggingFace Code Alpaca** were used to fine-tune for generation.

### Debugging Dataset
- Buggy/fixed code pairs were extracted from the **BugsInPy** dataset.
- We created a script `prepare_bugsinpy.py` to extract buggy/fixed examples and save them as `bug_fix_dataset.json`.

## Results
### Code Generation Mode
After running `test_model.py`, the fine-tuned model can:
- Accept natural language prompts (e.g., "Write a Python function to add two numbers")
- Generate relevant Python code with docstrings and logic

Example:
```
Input: Write a Python function to check if a number is prime.
Output:
def is_prime(n):
    if n <= 1:
        return False
    for i in range(2, int(n**0.5)+1):
        if n % i == 0:
            return False
    return True
```

### Debugging Mode
After running `train_debugging.py` and testing with `test_debugger.py`, the model:
- Accepts buggy Python code
- Outputs a suggested fix

Example:
```
Buggy Input:
def add_numbers(a, b)
    return a + b

Suggested Fix:
def add_numbers(a, b):
    return a + b
```

## Hugging Face and GitHub Links
- 🧠 [Hugging Face Model](https://huggingface.co/alezz12/FineTune-CodeLLaMA-Debugger)
- 🧾 [GitHub Repository](https://github.com/Aalezz/FineTune-CodeLLaMA-Debugger)

## Environment Setup
To run the project:
```bash
pip install -r requirements.txt
```
Ensure BugsInPy is cloned and dependencies such as `beautifulsoup4`, `lxml`, `gitpython` are installed.

## How to Use
- Run `train.py` to fine-tune the generation model
- Run `test_model.py` to interactively generate Python code
- Run `train_debugging.py` to fine-tune on debugging data
- Run `test_debugger.py` to detect and fix bugs interactively

## Project Goal
The goal is to build an intelligent Python assistant that:
- Helps developers write code with natural prompts
- Offers automatic bug detection and fixes

## Contributors
- AL-EZZ ALDUMAINI (العز الدميني)
- Bahçeşehir University, AI Capstone Project

## Token Used
- Model fine-tuned and hosted using Hugging Face CLI token: ✅ Logged and active

