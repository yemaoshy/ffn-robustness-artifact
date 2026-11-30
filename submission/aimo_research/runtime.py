"""Single-item GPU runner and bounded-memory raw-distribution uncertainty.

Prompt-end H follows official encode.py indexing (hidden_states[0] is embeddings;
last hidden state is final-normalized). F is the actual down_proj OUTPUT, not its input.
The autoregressive loop records raw model probabilities BEFORE temperature/top-p.
"""
from __future__ import annotations

import inspect
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, set_seed
from transformers.generation.logits_process import (
    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)

from .io import ROOT


def load_tokenizer(cfg):
    """Use the checkpoint tokenizer.json directly; reject non-round-tripping loads."""
    m = cfg["model"]
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        m["id"], revision=m["revision"], cache_dir=m["cache_dir"],
        local_files_only=m["local_files_only"], trust_remote_code=False)
    for text in ["Compute 2+3.", r"Let $x_1+x_2=12$. Find $x_1$.", "Math: rename α to β"]:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(tokens, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) != text:
            raise ValueError("Checkpoint tokenizer does not round-trip: " + repr(text))
    if tokenizer.eos_token_id is None:
        raise ValueError("Checkpoint tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: production model loading is disabled. Run smoke on CPU.")
    m = cfg["model"]
    kw = {"revision": m["revision"], "cache_dir": m["cache_dir"],
          "local_files_only": m["local_files_only"], "trust_remote_code": False}
    tokenizer = load_tokenizer(cfg)
    print("Loading cached model shards (CPU -> CUDA)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        m["id"], **kw, dtype=getattr(torch, m["dtype"]), attn_implementation=m["attention"])
    model.to("cuda").eval()
    print(f"Model ready: {torch.cuda.get_device_name(0)}; "
          f"allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    return model, tokenizer


def build_input(tokenizer, text, cfg):
    system = (ROOT / cfg["prompt"]["system_file"]).read_text(encoding="utf-8").strip()
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True, **cfg["prompt"]["chat_template_kwargs"])
    # No silent fallback or prompt truncation; these would change the experiment.
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] > cfg["generation"]["max_input_tokens"]:
        raise ValueError(f"input_too_long:{ids.shape[1]}")
    return ids, rendered


def _forward(model, **kwargs):
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = 1
    return model(**kwargs)


@torch.inference_mode()
def representations(model, ids, spec):
    """Save only selected final-token vectors; hooks removed even after errors."""
    layers = model.model.layers
    n = len(layers)
    storage, handles, metadata = {}, [], []

    def capture(key):
        def hook(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            storage[key] = value[0, -1].detach().float().cpu().numpy().copy()
        return hook

    try:
        for i in spec["hidden_state_indices"]:
            if not 0 <= i <= n:
                raise ValueError(f"Hidden-state index {i} outside [0,{n}]")
            if i == 0:
                key = "h_000"
                def embedding_hook(module, args, kwargs):
                    value = args[0] if args else kwargs["hidden_states"]
                    storage["h_000"] = value[0, -1].detach().float().cpu().numpy().copy()
                handles.append(layers[0].register_forward_pre_hook(embedding_hook, with_kwargs=True))
                metadata.append({"key": key, "module_name": "model.layers.0:input",
                                 "hidden_state_index": 0, "token_position": "input_last_token",
                                 "view": "hidden_state"})
                continue
            module = model.model.norm if i == n else layers[i - 1]
            name = "model.norm" if i == n else f"model.layers.{i - 1}"
            key = f"h_{i:03d}"
            handles.append(module.register_forward_hook(capture(key)))
            metadata.append({"key": key, "module_name": name, "hidden_state_index": i,
                             "token_position": "input_last_token", "view": "hidden_state"})
        for i in spec["ffn_block_indices"]:
            if not 0 <= i < n:
                raise ValueError(f"FFN block index {i} outside [0,{n - 1}]")
            key = f"f_{i:03d}"
            handles.append(layers[i].mlp.down_proj.register_forward_hook(capture(key)))
            metadata.append({"key": key, "module_name": f"model.layers.{i}.mlp.down_proj",
                             "block_index": i, "token_position": "input_last_token",
                             "view": "down_proj_output"})
        _forward(model, input_ids=ids, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    return storage, metadata


def token_summary(logits, token):
    logp = torch.log_softmax(logits.float(), dim=-1)
    probs = logp.exp()
    top, index = torch.topk(probs, 2, dim=-1)
    return (float(logp[0, token]), float(-(probs * logp).nan_to_num().sum()),
            float(top[0, 0]), float(top[0, 0] - top[0, 1]), int(index[0, 0]) == token)


@torch.inference_mode()
def generate(model, tokenizer, ids, cfg, seed, collect_uncertainty, progress=None):
    """One sequence, KV cache, no vocabulary-by-token matrix retained.

    This deliberately implements single-beam temperature/top-k/top-p sampling only;
    unsupported generation modes cannot silently enter a run.
    """
    set_seed(seed)
    gen = cfg["generation"]
    temperature = gen["temperature"]
    warpers = []
    if temperature > 0:
        if temperature != 1:
            warpers.append(TemperatureLogitsWarper(temperature))
        if gen["top_k"] > 0:
            warpers.append(TopKLogitsWarper(gen["top_k"]))
        if gen["top_p"] < 1:
            warpers.append(TopPLogitsWarper(gen["top_p"]))
    eos_value = model.generation_config.eos_token_id
    if eos_value is None:
        eos_value = tokenizer.eos_token_id
    eos = set(eos_value if isinstance(eos_value, list) else [eos_value]) - {None}
    past, generated, stats, elapsed = None, [], [], time.perf_counter()
    finish = "length"
    token_input = ids
    for _ in range(gen["max_new_tokens"]):
        mask = torch.ones((1, ids.shape[1] + len(generated)), dtype=torch.long, device=ids.device)
        output = _forward(model, input_ids=token_input, attention_mask=mask,
                          past_key_values=past, use_cache=True, return_dict=True)
        raw = output.logits[:, -1, :].float()
        if not torch.isfinite(raw).all():
            raise FloatingPointError("nonfinite_model_logits")
        scores = raw.clone()
        for warper in warpers:
            scores = warper(ids, scores)
        if temperature > 0:
            token = int(torch.multinomial(torch.softmax(scores, dim=-1), 1)[0, 0])
        else:
            token = int(scores.argmax(dim=-1)[0])
        generated.append(token)
        if progress:
            progress(1)
        if collect_uncertainty and token not in eos:
            stats.append(token_summary(raw, token))
        past = output.past_key_values
        if past is None:
            raise RuntimeError("Model did not provide KV cache")
        del output, raw, scores
        if token in eos:
            finish = "eos"
            break
        token_input = torch.tensor([[token]], dtype=torch.long, device=ids.device)
    metrics = None
    if collect_uncertainty and stats:
        from .vendor.uncertainty_metrics import compute_generation_confidence_metrics
        arr = np.asarray(stats, dtype=np.float64)
        u = cfg["uncertainty"]
        metrics = compute_generation_confidence_metrics(
            log_probs=arr[:, 0], probs=np.exp(arr[:, 0]), entropy=arr[:, 1],
            top1_probs=arr[:, 2], top2_margins=arr[:, 3], selected_is_top1=arr[:, 4],
            min_k_fraction=u["min_k_fraction"], high_conf_threshold=u["high_conf_threshold"],
            low_conf_threshold=u["low_conf_threshold"])
        if not all(np.isfinite(v) for v in metrics.values()):
            metrics = None
    return {"response": tokenizer.decode(generated, skip_special_tokens=True),
            "generated_token_ids": generated, "finish_reason": finish,
            "input_tokens": int(ids.shape[1]), "output_tokens": len(generated),
            "seconds": time.perf_counter() - elapsed, "uncertainty": metrics}
