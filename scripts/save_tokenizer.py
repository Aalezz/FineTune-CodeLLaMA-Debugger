from transformers import AutoTokenizer

# Load GPT-2 tokenizer (original one)
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Save it into your fine-tuned results folder
tokenizer.save_pretrained("C:/Users/HUAWEI/FineTune-CodeLLaMA-Debugger/scripts/results")
