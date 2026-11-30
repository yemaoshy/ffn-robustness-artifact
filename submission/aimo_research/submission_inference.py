"""DeepSeek fixed block28, F_norm+Delta64 balanced logistic, threshold0.5."""
from __future__ import annotations
import hashlib
import sys
import io
import json
import numpy as np
from .io import ROOT

MODEL_ID = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"


def asset_bytes(name):
    # Works both after extraction and through zipimport (competition packaging tests).
    path = str(ROOT / name)
    if hasattr(__loader__, "get_data"):
        return __loader__.get_data(path)
    return (ROOT / name).read_bytes()


def load_head():
    meta = json.loads(asset_bytes("probe/metadata.json"))
    content = asset_bytes("probe/linear.npz")
    if hashlib.sha256(content).hexdigest() != meta["linear_sha256"]:
        raise ValueError("Probe fingerprint mismatch")
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}
    if (meta["model_config"]["id"] != MODEL_ID or meta["selection"]["layer"] != 28
            or meta["threshold"] != 0.5 or meta["method"] != "F_norm+Delta64_logistic"
            or meta["generation"] != {"max_new_tokens":64,"temperature":0.0,"top_p":1.0,"top_k":0}):
        raise ValueError("Changed frozen inference contract")
    return meta, arrays


def feature_row(prompt_norm, prefix_norm):
    norms = np.asarray([prompt_norm, prefix_norm], dtype=np.float64)
    if not np.isfinite(norms).all() or (norms < 0).any():
        raise ValueError("Invalid FFN norms")
    delta = np.log(norms[1] + 1e-12) - np.log(norms[0] + 1e-12)
    return np.asarray([[norms[0], delta]], dtype=np.float64)


def score_row(arrays, row):
    dtype = np.dtype(str(np.asarray(arrays["input_dtype"]).item()))
    if dtype != np.dtype("float64"):
        raise ValueError("Unexpected probe dtype")
    x = np.array(row, dtype=dtype, copy=True)
    if x.shape != (1, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid feature row")
    x -= arrays["mean"]
    x /= arrays["scale"]
    score = float((x @ arrays["coef"] + arrays["intercept"])[0])
    if not np.isfinite(score):
        raise ValueError("Nonfinite probe score")
    # Stable sigmoid; True is the positive class.
    return float(1.0 / (1.0 + np.exp(-score))) if score >= 0 else float(np.exp(score) / (1.0 + np.exp(score)))


def capture_norm(model, ids, layer):
    """Process the full context; capture the selected down_proj OUTPUT at its last token."""
    import torch
    vectors = []
    def hook(module, args, output):
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Unexpected FFN output shape")
        vectors.append(output[0, -1].detach().float().cpu().numpy().copy())
    handle = model.model.layers[layer].mlp.down_proj.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, return_dict=True)
    finally:
        handle.remove()
    if len(vectors) != 1 or not np.isfinite(vectors[0]).all():
        raise ValueError("Missing/nonfinite FFN output")
    # Axis reduction on float32 matches the historical all-layer norm computation.
    return float(np.linalg.norm(np.stack(vectors), axis=1).astype(np.float64)[0])


def prepare_inputs(tokenizer, text, meta):
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": meta["system_text"].strip()},
         {"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        **meta["prompt_config"].get("chat_template_kwargs", {}))
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] > meta["max_input_tokens"]:
        raise ValueError("Submission prompt exceeds frozen input contract")
    return ids


def extract_features(model, tokenizer, text, meta):
    import torch
    from .runtime import generate
    ids = prepare_inputs(tokenizer, text, meta).to(model.get_input_embeddings().weight.device)
    layer = meta["selection"]["layer"]
    prompt_norm = capture_norm(model, ids, layer)
    answer = generate(model, tokenizer, ids, {"generation": meta["generation"]},
                      seed=meta["seed"], collect_uncertainty=False)
    generated = answer["generated_token_ids"]
    eos_value = model.generation_config.eos_token_id
    if eos_value is None:
        eos_value = tokenizer.eos_token_id
    eos = set(eos_value if isinstance(eos_value, list) else [eos_value]) - {None}
    if not 0 < len(generated) <= 64:
        raise ValueError("Invalid prefix length")
    positions = [i for i, token in enumerate(generated) if token in eos]
    if positions:
        if positions != [len(generated)-1] or answer["finish_reason"] != "eos":
            raise ValueError("Invalid EOS placement")
        tokens = generated[:-1]
    else:
        if len(generated) != 64 or answer["finish_reason"] != "length":
            raise ValueError("Unexpected prefix termination")
        tokens = generated
    if not tokens:
        # No Delta exists for an immediate EOS; explicit deployment fallback.
        return None, answer
    extended = torch.cat([ids, torch.tensor([tokens], dtype=ids.dtype, device=ids.device)], dim=1)
    prefix_norm = capture_norm(model, extended, layer)
    return feature_row(prompt_norm, prefix_norm), answer


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    if not problems:
        return []
    # Preserve the base submission's supported model/alias and effort routes.
    if model_id not in (MODEL_ID, "qwen3-8b:low") or reasoning_effort not in ("low", "default"):
        return [False for _ in problems]
    meta, arrays = load_head()
    from .runtime import load
    import torch
    model = tokenizer = None
    try:
        model, tokenizer = load({"model": {**meta["model_config"], "cache_dir": None, "local_files_only": True}})
        if len(model.model.layers) != 36 or model.config.hidden_size != 4096:
            raise ValueError("Unexpected DeepSeek architecture")
        result = []
        for text in problems:
            row, _ = extract_features(model, tokenizer, text, meta)
            if row is None:
                print("Immediate EOS: no Delta64 feature; returning False", file=sys.stderr)
                result.append(False)
            else:
                result.append(bool(score_row(arrays, row) >= meta["threshold"]))
        return result
    finally:
        del model, tokenizer
        torch.cuda.empty_cache()
