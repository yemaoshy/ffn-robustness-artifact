"""Frozen Skywork native-prompt block27 F_norm + Delta64 classifier."""
from importlib.resources import files
import gc
import hashlib
import inspect
import json
import math


def load_head():
    root = files(__package__)
    blob = root.joinpath('head.json').read_bytes()
    if hashlib.sha256(blob).hexdigest() != root.joinpath('head.sha256').read_text().strip():
        raise ValueError('Skywork head fingerprint mismatch')
    return json.loads(blob)


def score_features(prompt_norm, prefix_norm, head):
    if not all(math.isfinite(v) and v > 0 for v in [prompt_norm, prefix_norm]):
        raise ValueError('Skywork norms must be finite and positive')
    features = [prompt_norm, math.log(prefix_norm + 1e-12) - math.log(prompt_norm + 1e-12)]
    z = float(head['intercept'])
    for v, mean, scale, coef in zip(features, head['mean'], head['scale'], head['coef'], strict=True):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid Skywork feature scale')
        z += (v - mean) / scale * coef
    if not math.isfinite(z):
        raise ValueError('Nonfinite Skywork logit')
    if z >= 0:
        return 1. / (1. + math.exp(-z))
    value = math.exp(z)
    return value / (1. + value)


def prepare_inputs(tokenizer, text, head):
    rendered = tokenizer.apply_chat_template([{'role':'user','content':text}],
                                            tokenize=False, add_generation_prompt=True)
    ids = tokenizer(rendered, add_special_tokens=False, truncation=False)['input_ids']
    if not ids or len(ids) > head['max_input_tokens']:
        raise ValueError('Skywork input violates frozen 1..4096-token contract')
    return ids


def checked_snapshot(head):
    from pathlib import Path
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(repo_id=head['model_id'], revision=head['revision'],
        local_files_only=True, allow_patterns=list(head['snapshot_file_hashes'])))
    for name, expected in head['snapshot_file_hashes'].items():
        if hashlib.sha256((snapshot/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Skywork checkpoint fingerprint mismatch: '+name)
    index = json.loads((snapshot/'model.safetensors.index.json').read_text())
    if not all((snapshot/name).is_file() for name in set(index['weight_map'].values())):
        raise ValueError('Skywork offline model shards missing')
    return snapshot


def measure_prefix(start, step, choose, eos, cap):
    """Forward every selected non-EOS token, including the final endpoint token.

    Callbacks also permit replay of already collected real model transitions.
    """
    state, prompt_norm = start()
    trajectory, generated = [], []
    for _ in range(cap):
        token = choose(state)
        generated.append(token)
        if token in eos:
            break
        state, norm = step(state, token)
        trajectory.append(norm)
    if not trajectory:
        raise ValueError('Skywork emitted EOS before any non-EOS prefix; Delta undefined')
    return {'prompt_norm':prompt_norm, 'prefix_norm':trajectory[-1],
            'norm_trajectory':trajectory, 'generated_token_ids':generated,
            'non_eos_tokens':len(trajectory), 'forward_calls':1+len(trajectory),
            'finish_reason':'eos' if generated[-1] in eos else 'length'}


def extract_features(model, tokenizer, tokens, head):
    import numpy as np
    import torch
    if len(tokens)+head['max_new_tokens'] > model.config.max_position_embeddings:
        raise ValueError('Skywork context capacity exceeded')
    eos = set()
    for value in [getattr(model.generation_config,'eos_token_id',None), tokenizer.eos_token_id]:
        if value is not None:
            eos.update(value if isinstance(value,(list,tuple)) else [value])
    if not eos or not all(type(i) is int and i >= 0 for i in eos):
        raise ValueError('Skywork EOS IDs unavailable')
    ids = torch.tensor([tokens], dtype=torch.long, device=next(model.parameters()).device)
    mask = torch.ones_like(ids)
    captured = []
    keep_last = 'logits_to_keep' in inspect.signature(model.forward).parameters
    def hook(module, args, output):
        captured.append(output[0,-1].detach().float().clone())
    def forward(**kwargs):
        captured.clear()
        if keep_last:
            kwargs['logits_to_keep'] = 1
        output = model(**kwargs, use_cache=True, return_dict=True)
        if len(captured) != 1:
            raise ValueError('Skywork FFN hook did not fire exactly once')
        vector = captured[0].cpu().numpy().astype(np.float64)
        if vector.shape != (head['hidden_size'],) or not np.isfinite(vector).all():
            raise ValueError('Invalid Skywork FFN vector')
        return output, float(np.linalg.norm(vector))
    def start():
        return forward(input_ids=ids, attention_mask=mask)
    def step(state, token):
        nonlocal mask
        if state.past_key_values is None:
            raise ValueError('Skywork KV cache unavailable')
        mask = torch.cat([mask,mask.new_ones((1,1))],dim=1)
        return forward(input_ids=ids.new_tensor([[token]]), attention_mask=mask,
                       past_key_values=state.past_key_values)
    def choose(state):
        logits = state.logits[0,-1].float()
        if not bool(torch.isfinite(logits).all()):
            raise ValueError('Nonfinite Skywork raw logits')
        return int(torch.argmax(logits).item())
    handle = model.model.layers[head['block_index']].mlp.down_proj.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            return measure_prefix(start,step,choose,eos,head['max_new_tokens'])
    finally:
        handle.remove()
        captured.clear()


def predict(problems):
    if not problems:
        return []
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    head = load_head()
    snapshot = checked_snapshot(head)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for Skywork inference')
    model = None
    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(snapshot),local_files_only=True,
                                                           trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,
            trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa')
        model.to('cuda').eval()
        if len(model.model.layers)!=28 or model.config.hidden_size!=head['hidden_size']:
            raise ValueError('Skywork architecture mismatch')
        results = []
        for text in problems:
            torch.manual_seed(head['seed'])
            torch.cuda.manual_seed_all(head['seed'])
            tokens = prepare_inputs(tokenizer,text,head)
            measurement = extract_features(model,tokenizer,tokens,head)
            score = score_features(measurement['prompt_norm'],measurement['prefix_norm'],head)
            results.append(bool(score >= head['threshold']))
        return results
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
