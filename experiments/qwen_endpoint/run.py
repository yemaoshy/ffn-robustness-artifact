"""Refit the Qwen endpoint-token controls from the packaged features and folds."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QWEN = HERE.parent / 'nested_selection' / 'qwen'
sys.path.insert(0, str(QWEN))
from solver import fit_batch, metrics

GRID = np.array([0.1, 1., 10.])


def category(token):
    text = token.strip()
    if not text:
        return 'whitespace'
    if text.isdecimal():
        return 'digits'
    if text.isalpha():
        return 'letters'
    if all(unicodedata.category(char)[0] in 'PS' for char in text):
        return 'punctuation_or_symbol'
    return 'mixed'


def refit(labels, folds, continuous, categories):
    @lru_cache(None)
    def predict(train):
        indices = list(train)
        features = continuous
        if categories is not None:
            vocabulary = np.unique(categories[indices])
            indicators = categories[:, None] == vocabulary[None, :]
            features = np.column_stack([features, indicators])
        candidates = np.repeat(features[:, None, :], len(GRID), axis=1)
        return fit_batch(candidates[indices], labels[indices], candidates, GRID)[0]

    result = {}
    for fold in folds:
        train = fold['train']
        pool = np.full((len(labels), len(GRID)), np.nan)
        for inner in fold['inner']:
            valid = inner['valid']
            pool[valid] = predict(tuple(inner['train']))[valid]
        probs, truth = pool[train], labels[train]
        assert np.isfinite(probs).all()
        pred = probs >= .5
        ba = (pred[truth].mean(0) + (~pred[~truth]).mean(0)) / 2
        probs = np.clip(probs, 1e-12, 1-1e-12)
        loss = -np.where(truth[:, None], np.log(probs), np.log1p(-probs)).mean(0)
        best = min(np.flatnonzero(ba >= ba.max()-1e-12), key=lambda k: (loss[k], GRID[k]))
        i, = fold['test']
        score = float(predict(tuple(train))[i, best])
        result[i] = (score, int(score >= .5), GRID[best])
    return result


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Create a new output directory here')
    parser.add_argument('--inputs', type=Path, help='Directory produced by from_weights/run.py')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires assertions enabled')
    paths = [HERE.parent/'h2_table/inputs/Qwen.json.gz', QWEN/'source/cases.json', HERE/'token_text.json', QWEN/'solver.py', HERE/'expected.csv']
    manifest = json.loads((HERE/'sha256.json').read_text())
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name], path
    archive = json.loads(gzip.decompress(paths[0].read_bytes()))
    cases = {r['case_id']:r for r in json.loads(paths[1].read_bytes()) if r['label'] is not None}
    words = json.loads(paths[2].read_text())
    if args.inputs:
        from reconstructed import reconstructed
        archive, new_rows, new_words = reconstructed(args.inputs,archive,list(cases.values()))
        assert new_words == words
        cases = {r['case_id']: r for r in new_rows}
        words = new_words
    ids, folds = archive['ids'], archive['folds']
    assert len(set(ids)) == len(set(archive['groups'])) == len(ids) == len(folds) == 12 and set(ids) == set(cases)
    rows = [cases[key] for key in ids]
    labels = np.array([r['label'] for r in rows], dtype=bool)
    assert labels.tolist() == archive['labels'] and [r['group'] for r in rows] == archive['groups']
    assert all(r['non_eos_tokens'] == 64 for r in rows)
    tokens = np.array([r['endpoint_token'] for r in rows]); assert len(set(tokens)) == 12
    categories = np.array([category(words[str(t)]) for t in tokens])
    delta = np.array([np.log(r['norm_prefix'][0]+1e-12)-np.log(r['norm_prompt'][0]+1e-12) for r in rows])
    np.testing.assert_allclose(delta, np.array(archive['D'])[:, 0], rtol=0, atol=1e-12)
    assert sorted(i for f in folds for i in f['test']) == list(range(len(rows)))
    lookup, majority = {}, {}
    for f in folds:
        train, (i,) = f['train'], f['test']
        assert sorted(train+[i]) == list(range(len(rows)))
        assert sorted(j for inner in f['inner'] for j in inner['valid']) == sorted(train)
        assert all(sorted(inner['train']+inner['valid']) == sorted(train) for inner in f['inner'])
        same = [j for j in train if tokens[j] == tokens[i]]
        prior = labels[train].mean(); share = labels[same].mean() if same else prior
        majority[i] = (prior, int(prior >= .5), '')
        lookup[i] = (share, int((prior if share == .5 else share) >= .5), '')
    methods = {'lookup':lookup, 'majority':majority}
    empty = np.empty((len(rows), 0)); d0 = delta[:, None]
    for name, x, cats in [('ID',empty,tokens), ('D0',d0,None), ('ID+D0',d0,tokens), ('category',empty,categories), ('category+D0',d0,categories)]:
        methods[name] = refit(labels, folds, x, cats)
    summaries, predictions = [], []
    for name, result in methods.items():
        summaries.append(dict(method=name, **metrics(labels, [result[i][1] for i in range(len(rows))])))
        for j, f in enumerate(folds):
            i, = f['test']; score, pred, c = result[i]
            predictions.append(dict(method=name, case_id=ids[i], fold=j, label=int(labels[i]), token_id=tokens[i], token_text=json.dumps(words[str(tokens[i])]), category=categories[i], train_id_matches=int((tokens[f['train']]==tokens[i]).sum()), D0=delta[i], score=score, prediction=pred, C=c))
    with paths[-1].open(newline='') as file:
        expected = {(r['method'], r['case_id']):r for r in csv.DictReader(file)}
    assert len(expected) == len(predictions) == 84
    for row in predictions:
        ref = expected[row['method'],row['case_id']]
        assert all(row[key] == int(ref[key]) for key in ('fold','prediction','label'))
        assert row['C'] == (float(ref['C']) if ref['C'] else '') and abs(row['score']-float(ref['score'])) < 1e-8
    if args.out is None:
        parent = ROOT/'outputs/qwen-endpoint'; parent.mkdir(parents=True,exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=parent,prefix='run-'))
    else:
        out = args.out; out.mkdir(parents=True,exist_ok=False)
    save_csv(out/'summary.csv', summaries); save_csv(out/'per_case.csv', predictions)
    print(f'PASS: 84 held-out predictions, 12 distinct endpoint IDs, {out}')

if __name__ == '__main__':
    main()
