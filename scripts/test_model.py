from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# Path to your fine-tuned model
model_path = "C:/Users/HUAWEI/FineTune-CodeLLaMA-Debugger/scripts/results"

# Load config, tokenizer, model
config = AutoConfig.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained(model_path, config=config)
model = AutoModelForCausalLM.from_pretrained(model_path, config=config)

print("✅ Fine-tuned model loaded successfully!\n")

while True:
    prompt = input("🧠 Enter your code prompt (or type 'exit' to quit): ")

    if prompt.lower() == "exit":
        print("👋 Goodbye!")
        break

    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)

    generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n🔹Generated Code:\n")
    print(generated_code)
    print("\n" + "="*50 + "\n")
