"""Rebuild Table 1's cohort ledger directly from the two official source files."""
import argparse
import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import pyarrow.parquet as parquet

BASELINES_SHA = '8dd59857fedc708dc9bf3ce6cbc832db1cf85d64cf34855e90649a92a840d241'
TRAIN_SHA = 'e18eb44207e7987781ec2ff214793196038442bdc1466fdf5498f3e87ec58285'
MODEL_NAMES = {'allenai/Olmo-3-7B-Think': 'OLMo', 'Qwen/Qwen3.5-4B': 'Qwen',
               'Skywork/Skywork-OR1-Math-7B': 'Skywork'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def check_hash(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected official snapshot: {path}')


def rebuild(csv_file, train_file):
    check_hash(csv_file, BASELINES_SHA)
    check_hash(train_file, TRAIN_SHA)
    ledger = {key: [] for key in ('DeepSeek', 'OLMo', 'Qwen', 'Skywork')}
    mapping = []
    with csv_file.open(encoding='utf-8-sig', newline='') as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if (row['model_id'], row['permutation_type']) != ('qwen3-8b:low', 'OVERALL'):
                continue
            case = f"overall-{len(ledger['DeepSeek']):04d}"
            group = 'official-' + digest(row['original_problem'])[:24]
            label = {'True': True, 'False': False}[row['model_is_robust']]
            ledger['DeepSeek'].append([case, group, label])
            mapping.append(['DeepSeek', index, case, group, group, label])
    for index, row in enumerate(parquet.read_table(train_file).to_pylist()):
        name = MODEL_NAMES.get(row['model_id'])
        if not name or row['reasoning_effort'] != 'default':
            continue
        text, label = row['problem'], row['is_robust']
        if label is not None and type(label) is not bool:
            raise ValueError(f'Invalid label at row {index}')
        if name == 'Skywork':
            group = case = 'skywork-' + digest(text)[:24]
        else:
            normalized = ' '.join(unicodedata.normalize('NFC', text).split())
            group = hashlib.sha256(normalized.encode()).hexdigest()
            case = digest([row['model_id'], row['reasoning_effort'], group])
        ledger[name].append([case, case, label])
        mapping.append([name, index, case, case, group, label])
    for name in ('OLMo', 'Qwen'):
        ledger[name].sort()
    return ledger, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    ledger, mapping = rebuild(args.pilot, args.train)
    expected = json.loads((Path(__file__).resolve().parents[1] / 'experiments/table1/cohorts.json').read_bytes())
    for name, rows in ledger.items():
        if rows != expected[name]:
            raise ValueError(f'Ledger differs for {name}: {len(rows)} generated rows')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'cohorts.json').write_text(json.dumps(ledger, ensure_ascii=False) + '\n', encoding='utf-8')
    with (args.out / 'source_rows.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'source_row_zero_based', 'case_id', 'ledger_original', 'split_group', 'label'])
        writer.writerows(mapping)
    print(f'PASS: {len(mapping)} official rows match the release ledger (order, IDs, labels, nulls)')


if __name__ == '__main__':
    main()
