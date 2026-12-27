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
    check(value is not None and text and abs(value - float(text)) <= 2e-8, label)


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
    match(pearson, record['pearson_r'], key + ' r')
    match(fmean(map(abs, err)), record['mae'], key + ' MAE')
    match(math.sqrt(sse / len(y)), record['rmse'], key + ' RMSE')
    match(1 - sse / sy, record['r2'], key + ' R2')


def check_scores():
    cases = read('results/cases.csv')
    runs = read('results/metrics.csv')
    aliases = read('results/references.csv')
    valid = read('results/validation.csv')
    expected = (244, 288, 349, 739)
    check(tuple(map(len, (cases, runs, aliases, valid))) == expected, 'Ledger size')
    records = {r['run_id']: r for r in runs}
    check(len(records) == len(runs), 'Duplicate run')
    grouped = defaultdict(list)
    for run in runs:
        if run['seed_or_block'] == '42' and run['pearson_r']:
            check(float(run['pearson_r']) <= 0.90, run['run_id'] + ' Pearson r cutoff')
        grouped[run['case_id']].append(run)
        for field in ('entrypoint', 'score_file'):
            check((ROOT / run[field]).is_file(), run[field])
    check(len(grouped) == len(cases), 'Case count')
    for case in cases:
        key = case['case_id']
        part = grouped[key]
        check(len(part) == int(case['runs']), key)
        for name, col in [('r', 'pearson_r'), ('mae', 'mae'), ('rmse', 'rmse'), ('r2', 'r2')]:
            values = [float(r[col]) for r in part if r[col]]
            match(fmean(values) if values else None, case['mean_' + name], key + ' ' + col)
    for row in aliases:
        check(records[row['canonical_run']]['case_id'] == row['case_id'], row['record_id'])
    for row in valid + aliases:
        check((ROOT / row['source']).is_file(), row['source'])
    checked = set()
    n = 0
    for filename in sorted({r['prediction_file'] for r in runs} - {''}):
        by_run = defaultdict(list)
        with gzip.open(ROOT / filename, 'rt', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                by_run[row['run_id']].append(
                    (row['row_id'], float(row['pce']), float(row['predicted_pce']))
                )
        for key, values in by_run.items():
            check(key not in checked and records[key]['prediction_file'] == filename, key)
            score(values, records[key])
            checked.add(key)
            n += len(values)
    no_rows = {key for key, record in records.items() if not record['prediction_file']}
    check(len(no_rows) == 3 and checked == set(records) - no_rows, 'Prediction coverage')
    print(f'{len(cases)} cases, {len(runs)} runs, {len(valid)} validation records')
    print(f'{len(checked)} metric sets verified from {n:,} predictions')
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
    check(len(manifest) == len(listed) == 16 and listed == archived, 'Checkpoint manifest mismatch')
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
