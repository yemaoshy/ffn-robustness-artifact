"""Reconstruct native prompts, generation, and all-layer features for the paper's cohorts."""

import argparse
import gzip
import hashlib
import inspect
import json
import tempfile
import unicodedata
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
SYSTEM = (
    "You are a precise math problem solver. Solve the given problem step by step, then output "
    "your final answer on the last line in the exact format:\nANSWER: <your answer>\n"
    "This result should be an integer value or NaN if the given problem does not have a solution."
)
SYMBOLS = set(r"$\^_{}[]()+-*/=<>|%")
SEED = {"DeepSeek": 42, "Qwen": 20261102, "OLMo": 20261102, "Skywork": 20261101}


def read(p):
    return json.loads(p.read_bytes())


def prompt(tok, name, text):
    messages = [{"role": "user", "content": text}]
    if name == "DeepSeek":
        messages.insert(0, {"role": "system", "content": SYSTEM})
    options = {"enable_thinking": True} if name == "Qwen" else {}
    rendered = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **options
    )
    return tok(rendered, add_special_tokens=False)["input_ids"]


def load_snapshot(config, cache, verify):
    snap = (
        cache
        / ("models--" + config["repo"].replace("/", "--"))
        / "snapshots"
        / config["revision"]
    )
    index = read(snap / "model.safetensors.index.json")
    for shard in set(index["weight_map"].values()):
        if not (snap / shard).is_file():
            raise FileNotFoundError(snap / shard)
    if verify:
        for name, digest in config["files"].items():
            with (snap / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checkpoint hash mismatch: {name}")
    return snap


def collect(model, tok, name, prompt_ids, layer):
    import torch

    backbone = model.model.language_model if name == "Qwen" else model.model
    state, handles = {}, []
    active = False

    def hook(key):
        def take(module, args, output):
            if active:
                state[key] = output[0, -1].detach().float().cpu().numpy().copy()

        return take

    def norms():
        v = np.stack([state[i] for i in range(len(backbone.layers))])
        assert np.isfinite(v).all()
        return (
            np.linalg.norm(v, axis=1).astype(float)
            if name == "DeepSeek"
            else np.array([np.linalg.norm(row.astype(float)) for row in v])
        )

    device = model.device
    extra = (
        {"logits_to_keep": 1}
        if "logits_to_keep" in inspect.signature(model.forward).parameters
        else {}
    )
    eos = set()
    for value in [model.generation_config.eos_token_id, tok.eos_token_id]:
        if value is not None:
            eos.update(value if isinstance(value, list) else [value])
    assert eos
    ids = torch.tensor([prompt_ids], device=device)
    tokens, geom, endpoint_norms = [], {}, {}
    with torch.inference_mode():
        try:
            handles.extend(
                block.mlp.down_proj.register_forward_hook(hook(i))
                for i, block in enumerate(backbone.layers)
            )
            handles.append(backbone.norm.register_forward_hook(hook("rmsnorm")))
            past = None
            for t in range(65):
                active = t in (0, 64)
                x = ids if t == 0 else ids.new_tensor([[tokens[-1]]])
                output = model(
                    input_ids=x,
                    attention_mask=ids.new_ones((1, len(prompt_ids) + t)),
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                    **extra,
                )
                past = output.past_key_values
                if active:
                    endpoint_norms[t] = norms()
                    geom[f"rmsnorm_t{t:03}"] = state["rmsnorm"]
                    geom[f"ffn{layer}_t{t:03}"] = state[layer]
                if t < 64:
                    logits = output.logits[0, -1].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite logits")
                    token = int(logits.argmax())
                    tokens.append(token)
                    if token in eos:
                        raise ValueError(
                            f"EOS before archived endpoint at step {t + 1}"
                        )
                    if past is None:
                        raise ValueError("Missing KV cache")
            if name == "DeepSeek":
                # Historical static record: full LM call without a mask. Endpoint: full backbone, explicit mask.
                model(input_ids=ids, use_cache=False, return_dict=True, **extra)
                endpoint_norms[0] = norms()
                extended = ids.new_tensor([prompt_ids + tokens])
                backbone(
                    input_ids=extended,
                    attention_mask=torch.ones_like(extended),
                    use_cache=False,
                    return_dict=True,
                )
                endpoint_norms[64] = norms()
        finally:
            for handle in handles:
                handle.remove()
    return tokens, endpoint_norms[0], endpoint_norms[64], geom


def features(text, ids, p, e):
    b = [
        np.log1p(len(ids)),
        sum("0" <= c <= "9" for c in text) / len(text),
        sum(c in SYMBOLS or unicodedata.category(c) == "Sm" for c in text) / len(text),
    ]
    p, e = np.asarray(p, dtype=float), np.asarray(e, dtype=float)
    assert (
        p.shape == e.shape
        and np.isfinite(p).all()
        and np.isfinite(e).all()
        and min(p) >= 0
        and min(e) >= 0
    )
    return p.tolist(), (np.log(e + 1e-12) - np.log(p + 1e-12)).tolist(), b


def run_one(name, cfg, args, out):
    from transformers import AutoTokenizer, TokenizersBackend

    snap = load_snapshot(cfg, args.cache, args.hash_weights)
    tokenizer_class = AutoTokenizer if name == "OLMo" else TokenizersBackend
    tok = tokenizer_class.from_pretrained(
        snap, local_files_only=True, trust_remote_code=False
    )
    questions = read(HERE / f"{name}-questions.json")
    refs = {r["id"]: r for r in read(HERE / f"{name}-reference.json")}
    data = read(HERE / "splits.json")[name]
    by_id = {}
    vectors = []
    records = []
    if args.mode == "gpu":
        import torch, transformers

        if not torch.cuda.is_available():
            raise RuntimeError("GPU collection requires a visible CUDA device")
        torch.manual_seed(SEED[name])
        torch.cuda.manual_seed_all(SEED[name])
        np.random.seed(SEED[name])
        config = transformers.AutoConfig.from_pretrained(snap, local_files_only=True)
        cls = getattr(transformers, config.architectures[0])
        model = cls.from_pretrained(
            snap,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
    for q in questions:
        oid = q["id"]
        ref = refs[oid]
        ids = prompt(tok, name, q["text"])
        assert ids == ref["prompt"], (name, oid, "native prompt")
        if args.mode == "gpu":
            tokens, p, e, v = collect(model, tok, name, ids, cfg["layer"])
            vectors.append(v)
            assert tokens == ref["tokens"] == ref["geometry_tokens"], (
                name,
                oid,
                "generated tokens",
            )
        else:
            tokens, p, e = ref["tokens"], ref["prompt_norm"], ref["endpoint_norm"]
        by_id[oid] = features(q["text"], ids, p, e)
        records.append(
            dict(
                id=oid,
                prompt=ids,
                tokens=tokens,
                prompt_norm=list(p),
                endpoint_norm=list(e),
                endpoint_text=tok.decode(
                    tokens[-1:],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
            )
        )
    lookup = data["groups" if name == "DeepSeek" else "ids"]
    assert set(lookup) == set(by_id)
    for j, k in enumerate(["F", "D", "B"]):
        data[k] = [by_id[key][j] for key in lookup]
    outfile = out / f"{name}.json.gz"
    outfile.write_bytes(
        gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0)
    )
    (out / f"{name}-readings.json").write_text(json.dumps(records, ensure_ascii=False))
    if vectors:
        np.savez_compressed(
            out / f"{name}.npz",
            ids=[q["id"] for q in questions],
            labels=[q["label"] for q in questions],
            **{k: np.stack([v[k] for v in vectors]) for k in vectors[0]},
        )
    frozen = json.loads(
        gzip.decompress((HERE.parent / f"h2_table/inputs/{name}.json.gz").read_bytes())
    )
    for key in ["F", "D", "B"]:
        np.testing.assert_allclose(
            data[key], frozen[key], rtol=0, atol=1e-10, err_msg=f"{name}: {key}"
        )
    if name == "Qwen":
        words = read(HERE.parent / "qwen_endpoint/token_text.json")
        cases = {
            r["case_id"]: r
            for r in read(HERE.parent / "nested_selection/qwen/source/cases.json")
            if r["label"] is not None
        }
        for r in records:
            h = cases[r["id"]]
            assert (
                r["tokens"][-1] == h["endpoint_token"]
                and words[str(h["endpoint_token"])] == r["endpoint_text"]
            )
            np.testing.assert_allclose(
                [r["prompt_norm"][0], r["endpoint_norm"][0]],
                [h["norm_prompt"][0], h["norm_prefix"][0]],
                rtol=0,
                atol=1e-10,
            )
    print(
        "PASS",
        args.mode,
        name,
        len(questions),
        "questions,",
        len(lookup),
        "rows",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["archive", "gpu"], required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Hugging Face hub directory containing the four pinned snapshots",
    )
    parser.add_argument("--model", choices=list(SEED))
    parser.add_argument("--hash-weights", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    parent = PKG / "outputs/from-weights"
    parent.mkdir(parents=True, exist_ok=True)
    out = args.out or Path(tempfile.mkdtemp(dir=parent, prefix=args.mode + "-"))
    if args.out:
        out.mkdir(parents=True)
    models = read(HERE / "models.json")
    names = [args.model] if args.model else list(models)
    for name in names:
        run_one(name, models[name], args, out)
    print("PASS:", out)


if __name__ == "__main__":
    main()
