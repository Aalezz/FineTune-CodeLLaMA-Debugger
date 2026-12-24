"""Fine-tune Code Llama 7B with QLoRA on Python bug fixes and compare it with the original on held-out examples.

    python finetune.py

Needs a GPU with 15 GB of memory, such as a free Colab T4.
"""
import argparse
import json
import random
import re
from pathlib import Path

import sacrebleu
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = (
    "[INST] This Python code has a bug. Reply with the corrected code only, and change nothing else.\n"
    "```python\n{code}\n``` [/INST]\n```python\n"
)
END = "\n```"


def load_split(path: Path, seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (train, validation, test). Identical buggy code never appears in two of them."""
    unique = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            example = json.loads(line)
            unique.setdefault(example["buggy_code"], example)
    examples = sorted(unique.values(), key=lambda example: example["id"])
    random.Random(seed).shuffle(examples)
    return examples[30:], examples[20:30], examples[:20]


def score(predictions: list[str], examples: list[dict]) -> dict[str, float]:
    references = [example["fixed_code"] for example in examples]
    exact = sum(p.strip() == r.strip() for p, r in zip(predictions, references, strict=True))
    unchanged = sum(p.strip() == e["buggy_code"].strip() for p, e in zip(predictions, examples, strict=True))
    return {
        "exact_match": round(exact / len(examples), 4),
        "bleu": round(sacrebleu.corpus_bleu(predictions, [references]).score, 2),
        "returned_unchanged": round(unchanged / len(examples), 4),
    }


def load_model(name: str, four_bit: bool):
    if not four_bit:
        return AutoModelForCausalLM.from_pretrained(name).to(DEVICE)
    config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    return AutoModelForCausalLM.from_pretrained(name, quantization_config=config, device_map={"": 0})


def compute_loss(model, tokenizer, example: dict, max_tokens: int):
    """Loss on the corrected code only. The prompt is not part of what the model learns to write."""
    prompt = tokenizer(PROMPT.format(code=example["buggy_code"]))["input_ids"]
    answer = tokenizer(example["fixed_code"] + END, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = torch.tensor([(prompt + answer)[:max_tokens]], device=DEVICE)
    labels = ids.clone()
    labels[:, : len(prompt)] = -100
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss


def fits(tokenizer, example: dict, max_tokens: int) -> bool:
    return len(tokenizer(PROMPT.format(code=example["buggy_code"]) + example["fixed_code"])["input_ids"]) < max_tokens - 8


def train(model, tokenizer, examples: list[dict], validation: list[dict], args) -> int:
    """Train the adapters and keep the epoch with the lowest validation loss. Returns that epoch."""
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    rng = random.Random(0)
    best_epoch, best_loss, best_weights = 0, float("inf"), {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(examples)
        total = 0.0
        for step, example in enumerate(examples, 1):
            loss = compute_loss(model, tokenizer, example, args.max_tokens)
            scaler.scale(loss / args.accumulate).backward()
            total += loss.item()
            if step % args.accumulate == 0 or step == len(examples):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        model.eval()
        with torch.no_grad():
            losses = [compute_loss(model, tokenizer, e, args.max_tokens).item() for e in validation]
        validation_loss = sum(losses) / len(losses)
        print(f"epoch {epoch}: training loss {total / len(examples):.4f}, validation loss {validation_loss:.4f}", flush=True)
        if validation_loss < best_loss:
            best_epoch, best_loss = epoch, validation_loss
            best_weights = {name: p.detach().clone() for name, p in trainable.items()}
    with torch.no_grad():
        for name, weights in best_weights.items():
            trainable[name].copy_(weights)
    return best_epoch


@torch.no_grad()
def predict(model, tokenizer, examples: list[dict], max_tokens: int) -> list[str]:
    model.eval()
    predictions = []
    for example in examples:
        inputs = tokenizer(PROMPT.format(code=example["buggy_code"]), return_tensors="pt").to(DEVICE)
        length = inputs["input_ids"].shape[1]
        output = model.generate(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], do_sample=False,
            max_new_tokens=min(length + 100, max_tokens), pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(output[0, length:], skip_special_tokens=True)
        predictions.append(re.split(r"\n?```", text)[0])  # the code ends at the closing fence
    return predictions


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "bug_fixes.jsonl")
    parser.add_argument("--model", default="codellama/CodeLlama-7b-Instruct-hf")
    parser.add_argument("--output", type=Path, default=ROOT / "adapters")
    parser.add_argument("--results", type=Path, default=ROOT / "results.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--full-precision", action="store_true", help="skip 4-bit loading, for tests on a CPU")
    args = parser.parse_args(argv)
    torch.manual_seed(0)

    train_set, validation_set, test_set = load_split(args.data)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_set = [e for e in train_set if fits(tokenizer, e, args.max_tokens)]
    validation_set = [e for e in validation_set if fits(tokenizer, e, args.max_tokens)]
    model = load_model(args.model, not args.full_precision)

    report = {
        "model": args.model,
        "train_examples": len(train_set), "validation_examples": len(validation_set), "test_examples": len(test_set),
        "return_input_unchanged": score([e["buggy_code"] for e in test_set], test_set),
        "original": score(predict(model, tokenizer, test_set, args.max_tokens), test_set),
    }
    print(json.dumps(report, indent=2), flush=True)

    if not args.full_precision:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets)
    tuned = get_peft_model(model, config)
    trainable, total = tuned.get_nb_trainable_parameters()
    report["trainable_parameters_percent"] = round(100 * trainable / total, 2)
    report["best_epoch"] = train(tuned, tokenizer, train_set, validation_set, args)
    tuned.save_pretrained(args.output)
    del tuned, model
    torch.cuda.empty_cache()

    # Score the saved adapters on a fresh copy of the model, so the result is what others will get.
    saved = PeftModel.from_pretrained(load_model(args.model, not args.full_precision), args.output)
    predictions = predict(saved, tokenizer, test_set, args.max_tokens)
    report["fine_tuned"] = score(predictions, test_set)
    report["predictions"] = [{"id": e["id"], "model": p} for e, p in zip(test_set, predictions, strict=True)]
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))
    return report


if __name__ == "__main__":
    main()
