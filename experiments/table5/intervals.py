"""Pointwise descriptive intervals on archived OOF decisions, without refitting."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import beta

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True, type=Path)
ROOT = parser.parse_args().out
OUT = ROOT / "intervals"
OUT.mkdir()
SEED = 20261124


def read(name):
    with (ROOT / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cp(k, n, alpha):
    assert 0 <= k <= n and n > 0
    return np.array(
        [
            beta.ppf(alpha / 2, k, n - k + 1) if k else 0.0,
            beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0,
        ]
    )


def discordance(delta, alpha):
    # Simultaneous bounds for P(corrected) and P(spoiled), not marginal ACCs.
    return (
        cp(sum(delta == 1), len(delta), alpha)
        - cp(sum(delta == -1), len(delta), alpha)[::-1]
    )


def cluster_scores(groups, y, correct):
    u, g = np.unique(groups, return_inverse=True)
    assert (len(u), len(y)) == (137, 141)
    # One shared draw for every column; repeat the original groups with all rows.
    totals = np.zeros((len(u), 2 + 2 * correct.shape[1]), dtype=int)
    np.add.at(
        totals,
        g,
        np.column_stack((y, ~y, correct * y[:, None], correct * (~y)[:, None])),
    )
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(100):
        v = totals[rng.integers(len(u), size=(500, len(u)))].sum(axis=1)
        p, n = v[:, :1], v[:, 1:2]
        assert np.all(p > 0) and np.all(n > 0)
        tp, tn = np.hsplit(v[:, 2:], 2)
        batches.append(np.stack(((tp + tn) / (p + n), (tp / p + tn / n) / 2), axis=-1))
    return np.concatenate(batches)


def bounds(row, names, arr):
    for key, (lo, hi) in zip(names, arr, strict=True):
        assert -1 <= lo <= hi <= 1 and np.isfinite([lo, hi]).all()
        row[key + "_low"], row[key + "_high"] = lo, hi


summary = read("summary.csv")
data = defaultdict(dict)
for r in read("per_case.csv"):
    d = data[r["model"], r["method"]]
    assert r["case_id"] not in d
    assert r["label"] in ("0", "1") and r["prediction"] in ("0", "1")
    assert int(r["correct"]) == (r["prediction"] == r["label"])
    d[r["case_id"]] = r

marginal, pairs = [], []
for model in dict.fromkeys(r["model"] for r in summary):
    rows = [r for r in summary if r["model"] == model]
    methods = [r["method"] for r in rows]
    ref = data[model, methods[0]]
    ids = sorted(ref)
    y = np.array([ref[i]["label"] == "1" for i in ids])
    groups = [ref[i]["group"] for i in ids]
    for m in methods:
        d = data[model, m]
        assert d.keys() == ref.keys()
        assert all(
            d[i][k] == ref[i][k] for i in ids for k in ("label", "fold", "group")
        )
    correct = np.array(
        [[int(data[model, m][i]["correct"]) for m in methods] for i in ids]
    )
    deep = model == "DeepSeek"
    if deep:
        draws = cluster_scores(groups, y, correct)
    else:
        assert len(set(groups)) == len(ids)
    for j, r in enumerate(rows):
        h = correct[:, j]
        tp, tn = h[y].sum(), h[~y].sum()
        assert [len(y), sum(h), tp, tn, sum(~y) - tn, sum(y) - tp] == [
            int(r[k]) for k in ("n", "correct", "tp", "tn", "fp", "fn")
        ]
        assert np.allclose(
            [h.mean(), (h[y].mean() + h[~y].mean()) / 2],
            [float(r[k]) for k in ("accuracy", "BA")],
            rtol=0,
            atol=1e-12,
        )
        a = dict(r, original_groups=len(set(groups)))
        ci = (
            np.quantile(draws[:, j], [0.025, 0.975], axis=0).T
            if deep
            else [
                cp(sum(h), len(y), 0.05),
                (cp(tp, sum(y), 0.025) + cp(tn, sum(~y), 0.025)) / 2,
            ]
        )
        bounds(a, ("accuracy", "BA"), ci)
        a["interval_method"] = (
            "original-group percentile bootstrap"
            if deep
            else "ACC: CP; BA: Bonferroni CP"
        )
        marginal.append(a)
        if not r["comparator"]:
            continue
        k = methods.index(r["comparator"])
        delta = h - correct[:, k]
        assert [sum(delta == 1), sum(delta == -1)] == [
            int(r[s]) for s in ("fixed", "broken")
        ]
        assert np.allclose(
            [delta.mean(), (delta[y].mean() + delta[~y].mean()) / 2],
            [float(r[s]) for s in ("delta_accuracy", "delta_BA")],
            rtol=0,
            atol=1e-12,
        )
        b = {
            key: a[key]
            for key in (
                "model",
                "method",
                "comparator",
                "n",
                "original_groups",
                "fixed",
                "broken",
                "delta_accuracy",
                "delta_BA",
            )
        }
        ci = (
            np.quantile(draws[:, j] - draws[:, k], [0.025, 0.975], axis=0).T
            if deep
            else [
                discordance(delta, 0.025),
                (discordance(delta[y], 0.0125) + discordance(delta[~y], 0.0125)) / 2,
            ]
        )
        bounds(b, ("delta_accuracy", "delta_BA"), ci)
        b["interval_method"] = (
            "paired original-group percentile bootstrap"
            if deep
            else "Bonferroni CP on paired discordances"
        )
        pairs.append(b)

assert (len(marginal), len(pairs), sum(map(len, data.values()))) == (44, 24, 1914)
write("summary_with_intervals.csv", marginal)
write("paired_intervals.csv", pairs)
hashes = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (
        ROOT / "summary.csv",
        ROOT / "per_case.csv",
        Path(__file__),
        OUT / "summary_with_intervals.csv",
        OUT / "paired_intervals.csv",
    )
}
(OUT / "provenance.json").write_text(
    json.dumps(
        dict(
            sha256=hashes,
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            seed=SEED,
            group_draws=50000,
            point_rows_checked=44,
            paired_rows_checked=24,
        ),
        indent=2,
    )
)
