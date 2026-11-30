"""Frozen OLMo block index 5, single prompt FFN norm, balanced logistic."""
from __future__ import annotations
import hashlib
import inspect
import json
import numpy as np
from .io import ROOT

MODEL_ID = "allenai/Olmo-3-7B-Think"
REVISION = "d97e442d7cc678210054dbcc9b440894d62c89a4"


def load_head():
    path = str(ROOT / "olmo_probe/head.json")
    raw = __loader__.get_data(path) if hasattr(__loader__, "get_data") else (ROOT / "olmo_probe/head.json").read_bytes()
    meta = json.loads(raw)
    if (meta["model_id"] != MODEL_ID or meta["revision"] != REVISION or meta["layer"] != 5
            or meta["threshold"] != .5 or meta["feature"] != "F_norm"
            or meta["scale"] <= 0 or not np.isfinite([meta[k] for k in ["mean", "scale", "coef", "intercept"]]).all()):
        raise ValueError("Invalid frozen OLMo head")
    return meta


def probability(norm, meta):
    if not np.isfinite(norm) or norm < 0:
        raise ValueError("Invalid OLMo FFN norm")
    z = (float(norm) - meta["mean"]) / meta["scale"] * meta["coef"] + meta["intercept"]
    if not np.isfinite(z):
        raise ValueError("Nonfinite OLMo logit")
    return float(np.exp(-np.logaddexp(0., -z)))


def prepare_inputs(tokenizer, text, meta):
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if not 0 < ids.shape[1] <= meta["max_input_tokens"]:
        raise ValueError("OLMo prompt outside frozen input contract")
    return ids


def capture_norm(model, ids, meta):
    import torch
    captured = []
    def hook(module, args, output):
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Unexpected OLMo FFN output")
        vector = output[0, -1].detach().float().cpu().numpy().astype(np.float64)
        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite OLMo FFN output")
        captured.append(float(np.linalg.norm(vector)))
    handle = model.model.layers[meta["layer"]].mlp.down_proj.register_forward_hook(hook)
    try:
        extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, return_dict=True, **extra)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Missing OLMo FFN norm")
    return captured[0]


def load_model(meta):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for OLMo inference")
    kw = {"revision": meta["revision"], "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kw)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval()
    if len(model.model.layers) != 32 or model.config.hidden_size != 4096:
        raise ValueError("Unexpected OLMo architecture")
    return model, tokenizer


def are_robust(problems: list[str]) -> list[bool]:
    if not problems:
        return []
    import torch
    meta = load_head()
    model = tokenizer = None
    try:
        model, tokenizer = load_model(meta)
        result = []
        for text in problems:
            ids = prepare_inputs(tokenizer, text, meta).to(model.get_input_embeddings().weight.device)
            result.append(bool(probability(capture_norm(model, ids, meta), meta) >= meta["threshold"]))
        return result
    finally:
        del model, tokenizer
        torch.cuda.empty_cache()
