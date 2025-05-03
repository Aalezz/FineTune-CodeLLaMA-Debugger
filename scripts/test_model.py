from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# Path to your fine-tuned model
model_path = "D:/fine-tune-results"

# Load config, tokenizer, and model
config = AutoConfig.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained(model_path, config=config)
model = AutoModelForCausalLM.from_pretrained(model_path, config=config)

print(" Fine-tuned model loaded successfully!\n")

while True:
    # User enters buggy code
    user_input = input("🧠 Enter buggy code (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("👋 Goodbye!")
        break

    # Format input as prompt
    prompt = f"### Buggy:\n{user_input}\n### Fixed:\n"

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate model output
    outputs = model.generate(**inputs, max_new_tokens=100)

    # Decode and display the generated code
    generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Only show the part after '### Fixed:' to make output cleaner
    if "### Fixed:" in generated_code:
        generated_code = generated_code.split("### Fixed:")[-1].strip()

    print("\n🔧 Fixed Code:\n")
    print(generated_code)
    print("\n" + "=" * 50 + "\n")
