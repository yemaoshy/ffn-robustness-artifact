"""Refit both panels of revised Appendix C.1 (Table 7) from frozen Qwen inputs."""
import argparse
import csv
import gzip
import json
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
ROOT = EXPERIMENTS.parent
H2 = EXPERIMENTS / 'h2_table'
ENDPOINT = EXPERIMENTS / 'qwen_endpoint'
SOURCE = EXPERIMENTS / 'nested_selection' / 'qwen'
FEATURES = H2 / 'inputs' / 'Qwen.json.gz'
CASES = SOURCE / 'source' / 'cases.json'
EXTRA_REFERENCE = HERE / 'expected.csv'
TABLE2_REFERENCE = H2 / 'expected.csv.gz'
EPSILON = 1e-12

sys.dont_write_bytecode = True
sys.path.insert(0, str(EXPERIMENTS))
from h2_table import run as table2
from h2_table.qwen_solver import fit_batch


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_inputs(directory=None):
    hashes = json.loads((H2 / 'input_manifest.json').read_bytes())['sha256']
    endpoint_hashes = json.loads((ENDPOINT / 'sha256.json').read_bytes())
    assert table2.digest(FEATURES) == hashes[FEATURES.name] == endpoint_hashes[FEATURES.name]
    assert table2.digest(CASES) == endpoint_hashes[CASES.name]
    data = json.loads(gzip.decompress(FEATURES.read_bytes()))
    ids, groups, folds = data['ids'], data['groups'], data['folds']
    assert len(ids) == len(set(ids)) == len(groups) == len(set(groups)) == len(folds) == 12
    indices = list(range(len(ids)))
    assert sorted(i for fold in folds for i in fold['test']) == indices
    for fold in folds:
        train, test, inner = fold['train'], fold['test'], fold['inner']
        assert len(train) == len(inner) == 11 and len(test) == 1
        assert sorted(i for split in inner for i in split['valid']) == sorted(train)
        for a, b, total in [(train, test, indices),
                            *((s['train'], s['valid'], train) for s in inner)]:
            assert sorted(a + b) == sorted(total)
            assert {groups[i] for i in a}.isdisjoint(groups[i] for i in b)
    source = [row for row in json.loads(CASES.read_bytes()) if row['label'] is not None]
    if directory:
        from qwen_endpoint.reconstructed import reconstructed
        data, source, _ = reconstructed(directory, data, source)
    by_id = {row['case_id']: row for row in source}
    assert len(source) == len(ids) and by_id.keys() == set(ids)
    source = [by_id[case_id] for case_id in ids]
    assert [row['label'] for row in source] == data['labels']
    assert [row['group'] for row in source] == groups
    assert all(row['non_eos_tokens'] == 64 for row in source)
    static, dynamic = np.array(data['F']), np.array(data['D'])
    assert static.shape == dynamic.shape == (len(ids), 32)
    prompt = np.array([row['norm_prompt'][0] for row in source])
    endpoint = np.array([row['norm_prefix'][0] for row in source])
    assert np.isfinite(prompt).all() and np.isfinite(endpoint).all()
    assert (prompt >= 0).all() and (endpoint >= 0).all()
    np.testing.assert_array_equal(prompt, static[:, 0])
    p0, e0 = np.log(prompt + EPSILON), np.log(endpoint + EPSILON)
    np.testing.assert_allclose(e0 - p0, dynamic[:, 0], rtol=0, atol=EPSILON)
    return data, static, dynamic, p0, e0


def refit(data, scope, method, columns):
    """Each column matrix is keyed by layer and has one row per question."""
    labels = np.array(data['labels'], dtype=bool)
    params = [(layer, c) for layer in columns for c in table2.COMMON]
    cs = np.array([c for _, c in params])
    x = np.stack([columns[layer] for layer, _ in params], axis=1)
    assert np.isfinite(x).all()

    @lru_cache(None)
    def fitted(train):
        indices = list(train)
        return fit_batch(x[indices], labels[indices], x, cs)[0]

    rows = []
    for number, fold in enumerate(data['folds']):
        train = fold['train']
        (test,) = fold['test']
        pool = np.full((len(labels), len(params)), np.nan)
        for split in fold['inner']:
            valid = split['valid']
            pool[valid] = fitted(tuple(split['train']))[valid]
        assert np.isfinite(pool[train]).all()
        k, ba, loss, _ = table2.select(params, pool[train], labels[train])
        layer, c = params[k]
        probability = float(fitted(tuple(train))[test, k])
        rows.append(dict(model='Qwen', scope=scope, method=method, fold=number,
                         case_id=data['ids'][test], group=data['groups'][test],
                         label=int(labels[test]), prediction=int(probability >= 0.5),
                         probability=probability, layer=layer, C=c, threshold=0.5,
                         inner_BA=float(ba), inner_logloss=float(loss)))
    fitted.cache_clear()
    return rows


def verify_predictions(actual, reference):
    fields = ('scope', 'method', 'layer', 'case_id')
    expected = {tuple(row[k] for k in fields): row for row in reference}
    assert len(expected) == len(reference) == len(actual)
    for row in actual:
        key = tuple(str(row[k]) for k in fields)
        ref = expected.pop(key)
        for field in ('fold', 'label', 'prediction', 'C'):
            assert str(row[field]) == ref[field], (key, field)
        assert abs(row['probability'] - float(ref['probability'])) < 1e-8, key
    assert not expected


def paired_counts(reference, control):
    assert [(r['case_id'], r['label']) for r in reference] == [
        (r['case_id'], r['label']) for r in control]
    a = np.array([r['prediction'] == r['label'] for r in reference])
    b = np.array([r['prediction'] == r['label'] for r in control])
    return dict(both_correct=int((a & b).sum()), reference_only=int((a & ~b).sum()),
                control_only=int((~a & b).sum()), both_wrong=int((~a & ~b).sum()))


def endpoint_rows(norms, fixed_delta, token_rows):
    by_fold = {row['fold']: row for row in fixed_delta}
    runs = dict(norms)
    annotations = {}
    for row in token_rows:
        fold = int(row['fold'])
        base = by_fold[fold]
        assert row['case_id'] == base['case_id'] and int(row['label']) == base['label']
        assert int(row['train_id_matches']) == 0
        annotations[fold] = row
        runs.setdefault(row['method'], []).append(dict(
            **{k: base[k] for k in ('case_id', 'group', 'fold', 'label')},
            method=row['method'], prediction=int(row['prediction']),
            probability=float(row['score']), C=float(row['C']) if row['C'] else ''))
    for rows in runs.values():
        assert [row['fold'] for row in rows] == list(by_fold)
    for a, b in zip(fixed_delta, runs['D0'], strict=True):
        assert a['prediction'] == b['prediction'] and a['C'] == b['C']
        assert abs(a['probability'] - b['probability']) < 1e-8
    for lookup, one_hot, majority in zip(runs['lookup'], runs['ID'], runs['majority'], strict=True):
        assert lookup['prediction'] == one_hot['prediction'] == majority['prediction']
    return runs, annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New, non-existing output directory')
    parser.add_argument('--inputs', type=Path, help='Directory produced by from_weights/run.py')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires assertions enabled')
    if args.out is not None and args.out.exists():
        parser.error('--out must be a new directory')

    data, static, dynamic, p0, e0 = load_inputs(args.inputs)
    a_runs = {}
    for policy, scope, layers in [('fold_wise', 'adaptive', range(static.shape[1])),
                                  ('fixed_11', 'fixed', [table2.LAYERS['Qwen']]),
                                  ('fixed_0', 'fixed', [0])]:
        for method in ('F', 'D', 'F+D'):
            columns = {}
            for layer in layers:
                features = {'F': static[:, layer], 'D': dynamic[:, layer]}
                columns[layer] = np.column_stack([features[name] for name in method.split('+')])
            a_runs[policy, method] = refit(data, scope, method, columns)
    norms = {name: refit(data, 'norm', name, {0: feature[:, None]})
             for name, feature in [('P0', p0), ('E0', e0)]}
    # This runner refits the token controls and verifies its 84 reference predictions.
    with tempfile.TemporaryDirectory(prefix='qwen-endpoint-') as scratch:
        token_out = Path(scratch) / 'run'
        subprocess.run([sys.executable, '-B', str(ENDPOINT / 'run.py'), '--out',
                        str(token_out), *(['--inputs',str(args.inputs)] if args.inputs else [])], check=True, stdout=subprocess.DEVNULL)
        token_rows = read_csv(token_out / 'per_case.csv')

    # Check against the references only after the fits and selections are complete.
    with gzip.open(TABLE2_REFERENCE, 'rt', newline='', encoding='utf-8') as handle:
        table2_reference = [r for r in csv.DictReader(handle) if r['model'] == 'Qwen'
                            and r['scope'] in ('adaptive', 'fixed')]
    verify_predictions([r for (policy, _), rows in a_runs.items() if policy != 'fixed_0'
                        for r in rows], table2_reference)
    verify_predictions([r for (policy, _), rows in a_runs.items() if policy == 'fixed_0'
                        for r in rows] + [r for rows in norms.values() for r in rows],
                       read_csv(EXTRA_REFERENCE))

    b_runs, annotations = endpoint_rows(norms, a_runs['fixed_0', 'D'], token_rows)
    paired = [dict(reference='D0', control=name, **paired_counts(b_runs['D0'], b_runs[name]))
              for name in ('P0', 'E0')]
    layer27 = [i for i, row in enumerate(a_runs['fold_wise', 'D']) if row['layer'] == 27]
    paired.append(dict(reference='fixed_0_D', control='fold_wise_D_layer_27', **paired_counts(
        [a_runs['fixed_0', 'D'][i] for i in layer27],
        [a_runs['fold_wise', 'D'][i] for i in layer27])))
    assert paired[0]['reference_only'] == 6 and paired[0]['control_only'] == 0
    assert paired[1]['reference_only'] == paired[1]['control_only'] == 0
    assert any(a['probability'] != b['probability'] for a, b in zip(b_runs['D0'], b_runs['E0'], strict=True))
    assert len(layer27) == 3 and paired[2]['reference_only'] == 2 and paired[2]['both_correct'] == 1

    b_methods = {
        'P0': 'P0', 'E0': 'E0', 'D0': 'D0', 'lookup': 'exact_token_id',
        'category': 'token_character_category', 'ID+D0': 'D0+one_hot_token_id',
        'category+D0': 'D0+token_character_category',
    }
    table = [dict(panel='A', method=method, layer_policy=policy, **table2.score(rows))
             for (policy, method), rows in a_runs.items()]
    table += [dict(panel='B', method=label, layer_policy='', **table2.score(b_runs[name]))
              for name, label in b_methods.items()]
    panel_a = [dict(layer_policy=policy, **row) for (policy, _), rows in a_runs.items()
               for row in rows]
    panel_b = []
    for rows in b_runs.values():
        for row in rows:
            fold = row['fold']
            (i,) = data['folds'][fold]['test']
            token = annotations[fold]
            panel_b.append(dict(**{k: row[k] for k in ('method', 'fold', 'case_id', 'group',
                                                       'label', 'prediction', 'probability', 'C')},
                                P0=p0[i], E0=e0[i], D0=token['D0'], token_id=token['token_id'],
                                token_text=token['token_text'], category=token['category'],
                                train_id_matches=token['train_id_matches']))
    assert len(table) == 16 and len(panel_a) == len(panel_b) == 108

    out = args.out.resolve() if args.out is not None else None
    if out is None:
        parent = ROOT / 'outputs' / 'qwen-appendix'
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=parent, prefix='run-'))
    else:
        out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'table7.csv', table)
    write_csv(out / 'panel_a_per_case.csv', panel_a)
    write_csv(out / 'panel_b_per_case.csv', panel_b)
    write_csv(out / 'paired.csv', paired)
    audit_files = [Path(__file__).resolve(), H2 / 'run.py', H2 / 'qwen_solver.py',
                   H2 / 'input_manifest.json', FEATURES, CASES, SOURCE / 'solver.py',
                   ENDPOINT / 'run.py', ENDPOINT / 'token_text.json', ENDPOINT / 'sha256.json',
                   ENDPOINT / 'expected.csv', EXTRA_REFERENCE, TABLE2_REFERENCE]
    audit = dict(verified_predictions={'panel_a': len(panel_a), 'panel_b': len(panel_b)},
                 table_cells=len(table), distinct_endpoint_ids=len({r['token_id'] for r in panel_b}),
                 candidate_C=table2.COMMON, threshold=0.5, epsilon=EPSILON,
                 python=platform.python_version(), numpy=np.__version__, scipy=table2.scipy.__version__,
                 sha256={p.relative_to(ROOT).as_posix(): table2.digest(p) for p in audit_files})
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: 216 held-out predictions, 16 table cells, 12 distinct endpoint IDs, {out}')


if __name__ == '__main__':
    main()
