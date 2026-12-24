"""Run the whole script on a tiny, randomly initialised Llama, so no download or GPU is needed."""
import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from tokenizers.decoders import ByteLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from finetune import ROOT, load_split, main, score

DATA = ROOT / "bug_fixes.jsonl"


def test_split_has_no_shared_examples_and_is_stable():
    parts = load_split(DATA)
    assert [len(p) for p in parts] == [70, 10, 20]
    code = [e["buggy_code"] for part in parts for e in part]
    assert len(code) == len(set(code))
    assert load_split(DATA) == parts


def test_score():
    examples = [{"buggy_code": "return a", "fixed_code": "return a + b"}, {"buggy_code": "x", "fixed_code": "y"}]
    result = score(["return a + b", "x"], examples)
    assert result["exact_match"] == 0.5 and result["returned_unchanged"] == 0.5


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer, tokenizer.decoder = pre_tokenizers.ByteLevel(), ByteLevel()
    texts = [json.loads(line)["fixed_code"] for line in DATA.read_text().splitlines()]
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<s>", "</s>"]))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(folder)
    config = LlamaConfig(
        vocab_size=len(tokenizer.get_vocab()), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=4096, bos_token_id=1, eos_token_id=2,
    )
    LlamaForCausalLM(config).save_pretrained(folder)
    return folder


def test_whole_run(tiny_model, tmp_path):
    report = main([
        "--model", str(tiny_model), "--full-precision", "--epochs", "1", "--max-tokens", "300",
        "--output", str(tmp_path / "adapters"), "--results", str(tmp_path / "results.json"),
    ])
    assert report["train_examples"] > 0 and report["best_epoch"] == 1
    assert len(report["predictions"]) == 20
    assert (tmp_path / "adapters" / "adapter_config.json").exists()
