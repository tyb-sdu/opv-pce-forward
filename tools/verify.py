"""Check published scores and file links using the Python standard library."""

import argparse
import csv
import gzip
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def match(value, text, label):
    if value is None and text == '':
        return
    check(value is not None and math.isfinite(value), label)
    shown = f'{value:.2f}'
    if shown == '-0.00':
        shown = '0.00'
    check(text == shown, label)


def score(rows, record):
    key = record['run_id']
    check(len(rows) == int(record['n']), key + ' sample count')
    check(len(rows) == len({z[0] for z in rows}), key + ' duplicate sample')
    y = [obs for _, obs, _ in rows]
    p = [est for _, _, est in rows]
    my, mp = fmean(y), fmean(p)
    sy = sum((v - my) ** 2 for v in y)
    sp = sum((v - mp) ** 2 for v in p)
    err = [a - b for a, b in zip(y, p)]
    sse = sum(e * e for e in err)
    cov = sum((a - my) * (b - mp) for a, b in zip(y, p))
    pearson = cov / math.sqrt(sy * sp) if max(p) - min(p) > 1e-12 else None
    metrics = {
        'pearson_r': pearson,
        'mae': fmean(map(abs, err)),
        'rmse': math.sqrt(sse / len(y)),
        'r2': 1 - sse / sy,
    }
    for field, value in metrics.items():
        match(value, record[field], key + ' ' + field)
    return metrics


def check_scores():
    cases = read('results/cases.csv')
    runs = read('results/metrics.csv')
    aliases = read('results/references.csv')
    valid = read('results/validation.csv')
    expected = (245, 289, 350, 739)
    check(tuple(map(len, (cases, runs, aliases, valid))) == expected, 'Ledger size')
    records = {r['run_id']: r for r in runs}
    check(len(records) == len(runs), 'Duplicate run')
    grouped = defaultdict(list)
    for run in runs:
        grouped[run['case_id']].append(run)
        for field in ('entrypoint', 'score_file'):
            check((ROOT / run[field]).is_file(), run[field])
    check(len(grouped) == len(cases), 'Case count')
    for row in aliases:
        check(records[row['canonical_run']]['case_id'] == row['case_id'], row['record_id'])
    for row in valid + aliases:
        check((ROOT / row['source']).is_file(), row['source'])
    computed = {}
    n = 0
    for filename in sorted({r['prediction_file'] for r in runs} - {''}):
        by_run = defaultdict(list)
        with gzip.open(ROOT / filename, 'rt', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                by_run[row['run_id']].append(
                    (row['row_id'], float(row['pce']), float(row['predicted_pce']))
                )
        for key, values in by_run.items():
            check(key not in computed and records[key]['prediction_file'] == filename, key)
            computed[key] = score(values, records[key])
            n += len(values)
    no_rows = {key for key, record in records.items() if not record['prediction_file']}
    check(len(no_rows) == 3 and set(computed) == set(records) - no_rows, 'Prediction coverage')
    for key in no_rows:
        row = records[key]
        check(len(grouped[row['case_id']]) == 1, key + ' summary must be a single run')
        computed[key] = {
            field: float(row[field]) if row[field] else None
            for field in ('pearson_r', 'mae', 'rmse', 'r2')
        }
    for run in runs:
        # S053 is the Chemprop + LightGBM configuration published as an exception.
        value = computed[run['run_id']]['pearson_r']
        if run['seed_or_block'] == '42' and value is not None and run['case_id'] != 'S053':
            check(value <= 0.90, run['run_id'] + ' Pearson r cutoff')
    for case in cases:
        key = case['case_id']
        part = grouped[key]
        check(len(part) == int(case['runs']), key)
        for name, field in [('r', 'pearson_r'), ('mae', 'mae'), ('rmse', 'rmse'), ('r2', 'r2')]:
            values = [computed[row['run_id']][field] for row in part]
            present = [value for value in values if value is not None]
            match(fmean(present) if present else None, case['mean_' + name], key + ' ' + field)
    print(f'{len(cases)} cases, {len(runs)} runs, {len(valid)} validation records')
    print(f'{len(computed)-len(no_rows)} metric sets verified from {n:,} predictions')
    print('Summary only:', ', '.join(sorted(no_rows)))
    return grouped


def check_weights(grouped, full):
    manifest = read('models/manifest.csv')
    archived = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / 'models').rglob('*')
        if path.is_file() and path.suffix in {'.joblib', '.pt', '.pkl'}
    }
    listed = {item['path'] for item in manifest}
    check(len(manifest) == len(listed) == 18 and listed == archived, 'Checkpoint manifest mismatch')
    by_case = defaultdict(Counter)
    for item in manifest:
        for code in item['used_by'].split():
            check(code in grouped, code)
            by_case[code][item['kind']] += 1
        if full:
            path = ROOT / item['path']
            check(path.stat().st_size == int(item['bytes']), f'Fetch LFS object: {path}')
            with path.open('rb') as stream:
                check(hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256'], str(path))
    for code, entries in grouped.items():
        models = by_case[code]
        label = 'no-weights'
        if models['regressor'] > 1:
            label = 'ensemble'
        elif models['regressor']:
            label = 'encoder+estimator' if models['encoder'] else 'estimator'
        elif models['encoder']:
            label = 'encoder-only'
        check(all(entry['weights'] == label for entry in entries), code + ' weights')
    print(f'{len(manifest)} checkpoints:', 'SHA-256 verified' if full else 'index verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', action='store_true', help='Hash local LFS objects')
    args = parser.parse_args()
    check_weights(check_scores(), args.weights)
