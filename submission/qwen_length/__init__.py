"""Frozen, offline Qwen default token-length regression; no model forward."""
from functools import lru_cache
from importlib.resources import files
import hashlib
import json
import math

@lru_cache(maxsize=1)
def _assets():
    from tokenizers import Tokenizer
    from transformers import TokenizersBackend
    root = files(__package__)
    head = json.loads(root.joinpath("head.json").read_text(encoding="utf-8"))
    blobs = {}
    for name, expected in head["asset_hashes"].items():
        blob = root.joinpath("tokenizer", name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError("Qwen tokenizer fingerprint mismatch: " + name)
        blobs[name] = blob
    native = Tokenizer.from_str(blobs["tokenizer.json"].decode("utf-8"))
    native.no_padding()
    native.no_truncation()
    config = json.loads(blobs["tokenizer_config.json"])
    template = blobs["chat_template.jinja"].decode("utf-8")
    # Wrap the already-native Rust tokenizer; never AutoTokenizer conversion.
    renderer = TokenizersBackend(
        tokenizer_object=Tokenizer.from_str(blobs["tokenizer.json"].decode("utf-8")),
        chat_template=template,
        **{k: config[k] for k in ("bos_token", "eos_token", "pad_token", "unk_token")},
    )
    return head, renderer, native

def input_token_ids(text):
    _, renderer, native = _assets()
    prompt = renderer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True,
    )
    return native.encode(prompt, add_special_tokens=False).ids

def score_tokens(count, head):
    f = head["fitted"]
    return (math.log1p(count) - f["mean"]) / f["scale"] * f["coef"] + f["intercept"]

def predict(problems):
    if not problems:
        return []
    head, _, _ = _assets()
    result = []
    for text in problems:
        score = score_tokens(len(input_token_ids(text)), head)
        if not math.isfinite(score):
            raise ValueError("Qwen score is nonfinite")
        result.append(bool(score < head["threshold"]))
    return result
