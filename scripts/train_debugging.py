from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import load_dataset, Dataset
import json

# 1. Load the model and tokenizer
model_name = "t5-small"  # Light model for testing
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. Load your fake dataset
with open("scripts/bug_fix_dataset.json", "r") as f:
    data = json.load(f)

dataset = Dataset.from_list([
    {"input_text": "Fix the bug:\n" + sample["buggy_code"], "target_text": sample["fixed_code"]}
    for sample in data
])

# 3. Tokenization
def preprocess_function(examples):
    inputs = tokenizer(examples["input_text"], max_length=128, truncation=True, padding="max_length")
    targets = tokenizer(examples["target_text"], max_length=128, truncation=True, padding="max_length")
    inputs["labels"] = targets["input_ids"]
    return inputs

tokenized_dataset = dataset.map(preprocess_function, batched=True)

# 4. Training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./debugger-results",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=5,
    logging_dir='./logs',
    logging_steps=10,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    report_to="none",
)

# 5. Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    eval_dataset=tokenized_dataset,
)

# 6. Train
trainer.train()

# 7. Save
trainer.save_model("./debugger-results")
tokenizer.save_pretrained("./debugger-results")
