"""Re-fit the eleven surface-control methods from Table 2's frozen inputs. Run with python -B."""

import argparse, csv, gzip, importlib, json, sys, platform
from pathlib import Path
from functools import lru_cache
import numpy as np
import scipy

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument('--inputs',type=Path)
args = ap.parse_args()
out = args.out
pkg = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pkg / "experiments/h2_table"))
import run as t2

assert t2.COMMON == [0.1, 1.0, 10.0]
methods = ["L", "B", "F", "D", "F+D", "L+F", "L+D", "L+F+D", "B+F", "B+D", "B+F+D"]
summary = []
cases = []
selected = []
all_hashes = {}
audits = {}
hashes = json.loads((t2.HERE / "input_manifest.json").read_text())["sha256"]


def save(name, rows):
    with (out / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


for model in t2.LAYERS:
    path = t2.HERE / "inputs" / f"{model}.json.gz"
    assert t2.digest(path) == hashes[path.name]
    d = json.loads(gzip.decompress(path.read_bytes()))
    if args.inputs:
        path = args.inputs / path.name
        rebuilt = json.loads(gzip.decompress(path.read_bytes()))
        for k in ('ids','groups','labels','folds'): assert rebuilt[k] == d[k]
        for k in ('F','D','B'): np.testing.assert_allclose(rebuilt[k], d[k], rtol=0, atol=1e-10)
        d = rebuilt
        hashes['reconstructed/'+path.name] = t2.digest(path)
    F, D, B = map(np.asarray, (d["F"], d["D"], d["B"]))
    ids = d["ids"]
    groups = np.array(d["groups"])
    y = np.array(d["labels"], bool)
    n = len(y)
    assert F.shape == D.shape and B.shape == (n, 3) and len(set(ids)) == n
    fit = importlib.import_module(model.lower() + "_solver").fit_batch
    splits = []
    pred = {}
    for f in d["folds"]:
        tr, te = f["train"], f["test"]
        inn = [(s["train"], s["valid"]) for s in f["inner"]]
        splits.append((tr, te, inn))
        for a, b, whole in [(tr, te, list(range(n)))] + [(a, b, tr) for a, b in inn]:
            assert sorted(a + b) == sorted(whole) and set(groups[a]).isdisjoint(
                groups[b]
            )
        assert sorted(i for _, v in inn for i in v) == sorted(tr)
    assert sorted(i for _, te, _ in splits for i in te) == list(range(n))
    for method in methods:
        parts = method.split("+")
        active = "F" in parts or "D" in parts
        scope = "adaptive" if active else "baseline"
        params = [
            (l, c) for l in (range(F.shape[1]) if active else [-1]) for c in t2.COMMON
        ]

        def cols(l):
            pieces = {
                "B": B,
                "L": B[:, 0, None],
                "F": F[:, l, None],
                "D": D[:, l, None],
            }
            return np.column_stack([pieces[k] for k in parts])

        x = np.stack([cols(l) for l, c in params], axis=1)
        assert np.isfinite(x).all()
        cs = np.array([c for l, c in params])

        @lru_cache(None)
        def fitted(train):
            i = list(train)
            return fit(x[i], y[i], x, cs)[0]

        rows = []
        p_all = np.empty(n, dtype=bool)
        for fold, (tr, te, inner) in enumerate(splits):
            pool = np.full((n, len(params)), np.nan)
            for a, b in inner:
                pool[b] = fitted(tuple(a))[b]
            assert np.isfinite(pool[tr]).all()
            k, ba, loss, _ = t2.select(params, pool[tr], y[tr])
            th = 0.5
            l, c = params[k]
            probs = fitted(tuple(tr))[te, k]
            p_all[te] = probs >= th
            setting = dict(layer=l if active else "", C=c, threshold=th)
            selected.append(
                dict(
                    model=model,
                    method=method,
                    fold=fold,
                    **setting,
                    inner_BA=ba,
                    inner_logloss=loss,
                )
            )
            for i, p in zip(te, probs, strict=True):
                rows.append(
                    dict(
                        model=model,
                        method=method,
                        case_id=ids[i],
                        group=groups[i],
                        fold=fold,
                        label=int(y[i]),
                        prediction=int(p_all[i]),
                        correct=int(p_all[i] == y[i]),
                        probability=p,
                        **setting,
                    )
                )
        fitted.cache_clear()
        cases += rows
        pred[method] = p_all
        s = dict(
            model=model,
            method=method,
            **t2.score(rows),
            comparator="",
            fixed="",
            broken="",
            delta_accuracy="",
            delta_BA="",
        )
        if active and parts[0] in ("B", "L"):
            ref = pred[parts[0]]
            h = ref == y
            g = p_all == y
            s.update(
                comparator=parts[0],
                fixed=int((g & ~h).sum()),
                broken=int((h & ~g).sum()),
                delta_accuracy=g.mean() - h.mean(),
                delta_BA=(g[y].mean() + g[~y].mean() - h[y].mean() - h[~y].mean()) / 2,
            )
        summary.append(s)
    print(model, "fit complete", flush=True)
# Verify matched Table 2 controls AFTER all fitting: layer, C, threshold, labels, decisions, probabilities.
archive = pkg / "outputs/h2-table/unified-20261128/per_case.csv"
with archive.open() as h:
    base = {
        (r["model"], "L" if r["method"] == "length" else r["method"], r["case_id"]): r
        for r in csv.DictReader(h)
        if (
            r["scope"] == "adaptive"
            or (r["scope"] == "baseline" and r["method"] in ("length", "B"))
        )
    }
matched = 0
maxerr = 0
for r in cases:
    if r["method"] not in ("L", "B", "F", "D", "F+D"):
        continue
    ref = base.pop((r["model"], r["method"], r["case_id"]))
    matched += 1
    for k in ["group", "fold", "layer", "C", "threshold", "label", "prediction"]:
        assert str(r[k]) == ref[k], (r, k, ref)
    diff = abs(float(r["probability"]) - float(ref["probability"]))
    maxerr = max(diff, maxerr)
    assert diff < 1e-8
assert (
    matched == 870
    and not base
    and (len(summary), len(cases), len(selected)) == (44, 1914, 418)
)
save("summary.csv", summary)
save("per_case.csv", cases)
save("per_fold.csv", selected)
files = [Path(__file__), archive, t2.HERE / "run.py", *t2.HERE.glob("*_solver.py")]
(out / "audit.json").write_text(
    json.dumps(
        dict(
            common_C=t2.COMMON,
            threshold=0.5,
            prefix=64,
            cohort_input_sha256=hashes,
            sha256={p.name: t2.digest(p) for p in files},
            cells=44,
            predictions=1914,
            fold_selections=418,
            table2_matched=matched,
            max_shared_probability_error=maxerr,
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
        indent=2,
    )
)
print(
    "PASS: 44 cells, 1914 OOF predictions, 418 selections, 870 matched Table 2 records; max probability error:",
    maxerr,
)
