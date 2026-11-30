"""Qwen3.5: independent F11/F28/D0 logistic heads and two-of-three voting."""
from __future__ import annotations
import inspect
import json
import numpy as np
from .io import ROOT

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def load_head():
    path = ROOT / "qwen_vote/head.json"
    raw = __loader__.get_data(str(path)) if hasattr(__loader__, "get_data") else path.read_bytes()
    meta = json.loads(raw)
    if (meta["model_id"] != MODEL_ID or meta["revision"] != REVISION
            or meta["threshold"] != .5 or meta["votes_required"] != 2
            or [h["name"] for h in meta["heads"]] != ["F11", "F28", "D0"]):
        raise ValueError("Invalid frozen Qwen voting head")
    for h in meta["heads"]:
        if h["scale"] <= 0 or not np.isfinite([h[k] for k in ("mean", "scale", "coef", "intercept")]).all():
            raise ValueError("Invalid Qwen logistic parameters")
    return meta


def probabilities(features, meta):
    values = np.asarray(features, dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values[:2] < 0):
        raise ValueError("Invalid Qwen voting features")
    z = np.array([(v-h["mean"])/h["scale"]*h["coef"]+h["intercept"]
                  for v, h in zip(values, meta["heads"], strict=True)])
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite Qwen logistic output")
    return np.exp(-np.logaddexp(0., -z)).tolist()


def vote(features, meta):
    return bool(sum(p >= meta["threshold"] for p in probabilities(features, meta)) >= meta["votes_required"])


def prepare_inputs(tokenizer, text, meta):
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if not 0 < ids.shape[1] <= meta["max_input_tokens"]:
        raise ValueError("Qwen prompt outside frozen input contract")
    return rendered, ids


def capture_features(model, tokenizer, ids, meta):
    """Process each non-EOS generated token, including token64, before reading D0."""
    import torch
    cap = meta["max_new_tokens"]
    if ids.shape[1]+cap > model.config.text_config.max_position_embeddings:
        raise ValueError("Qwen context capacity exceeded")
    eos = set()
    for value in (model.generation_config.eos_token_id, tokenizer.eos_token_id):
        if value is not None:
            eos.update(value if isinstance(value, (list, tuple)) else [value])
    if not eos:
        raise ValueError("Qwen EOS IDs unavailable")
    torch.manual_seed(meta["seed"])
    torch.cuda.manual_seed_all(meta["seed"])
    captured, handles, generated = {}, [], []
    def hook(layer):
        def capture(module, args, output):
            vector = output[0, -1].detach().float().cpu().numpy().astype(np.float64)
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite Qwen FFN output")
            captured[layer] = float(np.linalg.norm(vector))
        return capture
    extra = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    def forward(**kwargs):
        captured.clear()
        return model(**kwargs, **extra, use_cache=True, return_dict=True)
    try:
        for layer in (0, 11, 28):
            handles.append(model.model.language_model.layers[layer].mlp.down_proj.register_forward_hook(hook(layer)))
        with torch.inference_mode():
            mask = torch.ones_like(ids)
            output = forward(input_ids=ids, attention_mask=mask)
            prompt = dict(captured)
            if set(prompt) != {0, 11, 28} or min(prompt.values()) <= 0:
                raise ValueError("Missing Qwen prompt norms")
            endpoint = None
            for _ in range(cap):
                logits = output.logits[0, -1].float()
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Nonfinite Qwen logits")
                token = int(torch.argmax(logits).item())
                generated.append(token)
                if token in eos:
                    break
                if output.past_key_values is None:
                    raise ValueError("Qwen KV cache missing")
                mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
                output = forward(input_ids=ids.new_tensor([[token]]), attention_mask=mask,
                                 past_key_values=output.past_key_values)
                endpoint = captured[0]
            if endpoint is None or endpoint <= 0:
                raise ValueError("Delta64 is unavailable: no processed non-EOS token")
            delta = float(np.log(endpoint+1e-12)-np.log(prompt[0]+1e-12))
            ended = generated[-1] in eos
            return {"features": [prompt[11], prompt[28], delta],
                    "prompt_norms": {str(k): v for k, v in prompt.items()},
                    "endpoint_norm_0": endpoint, "generated_token_ids": generated,
                    "non_eos_tokens": len(generated)-int(ended),
                    "finish_reason": "eos" if ended else "length", "truncated": not ended}
    finally:
        for handle in handles:
            handle.remove()


def load_model(meta):
    import torch
    import transformers
    from transformers import AutoConfig, TokenizersBackend
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Qwen voting inference")
    kw = {"revision": REVISION, "local_files_only": True, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(MODEL_ID, **kw)
    cls = getattr(transformers, config.architectures[0])
    tokenizer = TokenizersBackend.from_pretrained(MODEL_ID, **kw)
    model = cls.from_pretrained(MODEL_ID, **kw, dtype=torch.bfloat16,
                    device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    if len(model.model.language_model.layers) != 32 or model.config.text_config.hidden_size != 2560:
        raise ValueError("Unexpected Qwen architecture")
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
            _, ids = prepare_inputs(tokenizer, text, meta)
            ids = ids.to(next(model.parameters()).device)
            measurement = capture_features(model, tokenizer, ids, meta)
            result.append(vote(measurement["features"], meta))
        return result
    finally:
        del model, tokenizer
        torch.cuda.empty_cache()
