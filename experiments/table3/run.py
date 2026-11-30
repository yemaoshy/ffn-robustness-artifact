"""Build manuscript Table 3 from the adaptive predictions of a Table 2 run."""
import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Outer folds, labelled rows (not unique problems for DeepSeek), number of layers.
MODELS = {'DeepSeek': (5, 141, 36), 'OLMo': (9, 9, 32),
          'Qwen': (12, 12, 32), 'Skywork': (12, 12, 28)}
METHODS = {'F': 'F_l', 'D': 'D_l', 'F+D': 'F_l+D_l'}
HEADER = ['model', 'features', 'folds', 'layer (fold count)', 'correct/total',
          'accuracy_pct', 'balanced_accuracy_pct']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def adaptive(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return [row for row in csv.DictReader(handle) if row['scope'] == 'adaptive']


def build(source):
    cases = adaptive(source / 'per_case.csv')
    folds = adaptive(source / 'per_fold.csv')
    groups = {(model, method) for model in MODELS for method in METHODS}
    for rows in (cases, folds):
        require({(r['model'], r['method']) for r in rows} == groups, 'unexpected model/feature groups')
    output, tex_rows, preferences = [], [], []
    for model, (k, n, depth) in MODELS.items():
        cohort = None
        for method, symbol in METHODS.items():
            name = f'{model}/{method}'
            c, f = ([r for r in rows if (r['model'], r['method']) == (model, method)]
                    for rows in (cases, folds))
            chosen = {r['fold']: (int(r['layer']), float(r['C'])) for r in f}
            require(len(f) == len(chosen) == k and len(c) == n, f'{name}: bad fold or case count')
            require(all(0 <= layer < depth and strength in (0.1, 1, 10)
                        for layer, strength in chosen.values()), f'{name}: invalid candidate')
            require(set(chosen) == {r['fold'] for r in c}, f'{name}: unmatched folds')
            require(all(chosen[r['fold']] == (int(r['layer']), float(r['C'])) for r in c),
                    f'{name}: per-case and per-fold selections differ')
            ids = {r['case_id']: (r['group'], r['fold'], r['label']) for r in c}
            require(len(ids) == n and (cohort is None or cohort == ids), f'{name}: inconsistent cases')
            cohort = ids
            labels = Counter(r['label'] for r in c)
            require(set(labels) == {'0', '1'} and all(r['prediction'] in labels for r in c),
                    f'{name}: invalid labels or predictions')
            hits = Counter(r['label'] for r in c if r['label'] == r['prediction'])
            correct = f'{sum(hits.values())}/{n}'
            accuracy = f'{100 * sum(hits.values()) / n:.2f}'
            ba = f'{50 * sum(hits[v] / labels[v] for v in labels):.2f}'
            counts = Counter(layer for layer, _ in chosen.values())  # one vote per fold, not per case
            solo, top = Counter(), Counter()
            for row in f:
                winners = json.loads(row['top_BA_layers'])
                layer = int(row['layer'])
                require(winners == sorted(set(winners)) and layer in winners and
                        all(0 <= v < depth for v in winners), f'{name}: invalid top-BA layers')
                top.update(winners)
                if len(winners) == 1:
                    solo[layer] += 1
            for layer in range(depth):
                preferences.append([model, method, layer, k, counts[layer], solo[layer],
                                    counts[layer]-solo[layer], top[layer]-counts[layer]])
            layers = ', '.join(f'{layer} ({count})' for layer, count in
                               sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
            output.append([model, method, k, layers, correct, accuracy, ba])
            tex_rows.append(f'{model} & ${symbol}$ & {k} & {layers} & {correct} & {ba} ' + r'\\')
    return output, tex_rows, len(cases), len(folds), preferences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'outputs/h2-table/unified-20261128',
                        help='Table 2 run containing per_case.csv and per_fold.csv')
    parser.add_argument('--out', type=Path, help='New directory; default: outputs/table3/run-*')
    args = parser.parse_args()
    rows, tex_rows, n, k, preferences = build(args.input)
    # Only after computing the results, check the 12 printed rows against the current manuscript.
    paper = (ROOT/'manuscript/body_en.tex').read_text(encoding='utf8')
    table = paper.split(r'\label{tab:adaptive-selection}', 1)[1].split(r'\end{table}', 1)[0]
    printed = [line.strip() for line in table.splitlines() if line.strip().startswith(tuple(m+' &' for m in MODELS))]
    require(printed == tex_rows, 'computed rows differ from manuscript Table 3')
    if args.out is None:
        parent = ROOT/'outputs/table3'; parent.mkdir(exist_ok=True, parents=True)
        out = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
    else:
        out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    with (out/'table3.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(HEADER); writer.writerows(rows)
    with (out/'layer_preference.csv').open('w', encoding='utf8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['model','method','layer','folds','selected','selected_solo','selected_tied','top_not_selected'])
        writer.writerows(preferences)
    tex = [r'\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}lrlrr@{}}', r'\toprule',
           r'Model & Features & Folds & Selected layers (count) & Correct & BA (\%) \\', r'\midrule']
    for i, line in enumerate(tex_rows):
        if i and i % len(METHODS) == 0:
            tex.append(r'\midrule')
        tex.append(line)
    (out/'table3.tex').write_text('\n'.join(tex + [r'\bottomrule', r'\end{tabular*}', '']), encoding='utf8')
    print(f'PASS: {len(rows)} manuscript rows; {n} adaptive predictions; {k} fold selections; {out}')


if __name__ == '__main__':
    main()
