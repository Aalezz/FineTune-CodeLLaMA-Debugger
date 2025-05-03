from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd

# 1. Load your custom dataset from CSV
df = pd.read_csv("scripts/prepared_data.csv")

# 2. Rename columns for compatibility
df = df.rename(columns={"buggy_code": "input", "fixed_code": "target"})

# 3. Convert the DataFrame into a Hugging Face Dataset
dataset = Dataset.from_pandas(df)

# 4. Load GPT-2 tokenizer and model
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

# 5. Define tokenization function
def tokenize_function(example):
    inputs = tokenizer(
        example["input"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            example["target"],
            truncation=True,
            padding="max_length",
            max_length=128
        )
    inputs["labels"] = labels["input_ids"]
    return inputs

# 6. Tokenize the dataset
tokenized_datasets = dataset.map(tokenize_function)

# 7. Define training arguments (output saved to D: drive)
training_args = TrainingArguments(
    output_dir="D:/fine-tune-results",
    overwrite_output_dir=True,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=1,
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=100,
    report_to="none",
    save_total_limit=1
)

# 8. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    eval_dataset=tokenized_datasets,
)

# 9. Start training
print(f"✅ Starting training with {len(tokenized_datasets)} samples...\n")
trainer.train()

# 10. Save final model and tokenizer
trainer.save_model("D:/fine-tune-results")
tokenizer.save_pretrained("D:/fine-tune-results")
print("\n✅ Training complete. Model saved to D:/fine-tune-results")
