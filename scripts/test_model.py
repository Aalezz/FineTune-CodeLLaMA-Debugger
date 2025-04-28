from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset

# 1. Load a small model and tokenizer (GPT-2 for now)
model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 2. Load a small part of a dataset (for testing only)
dataset = load_dataset("code_search_net", "python", split="train[:1%]", trust_remote_code=True)

# 3. Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["func_code_string"], truncation=True, padding="max_length", max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 4. Set up training arguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=1,
    evaluation_strategy="no",
    save_strategy="epoch",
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

# 7. Save the fine-tuned model properly
trainer.save_model("./results")
tokenizer.save_pretrained("./results")  # (also save tokenizer!)
