from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset

# 1. Load a small model and tokenizer (GPT-2)
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # ✅ Important: fix padding
model = AutoModelForCausalLM.from_pretrained(model_name)

# 2. Load a small dataset (1% for testing)
dataset = load_dataset("code_search_net", "python", split="train[:1%]", trust_remote_code=True)

# 3. Tokenize the dataset
def tokenize_function(examples):
    tokens = tokenizer(
        examples["func_code_string"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )
    tokens["labels"] = tokens["input_ids"].copy()  # ✅ This line fixes training loss!
    return tokens

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 4. Set up training arguments
training_args = TrainingArguments(
    output_dir="./results",
    overwrite_output_dir=True,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=1,
    save_strategy="epoch",  # ✅ No evaluation_strategy
    logging_strategy="steps",
    logging_steps=100,
    report_to="none",
    save_total_limit=1,
)

# 5. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    eval_dataset=tokenized_datasets,
)

# 6. Train the model
trainer.train()

# 7. Save model and tokenizer
trainer.save_model("./results")
tokenizer.save_pretrained("./results")
