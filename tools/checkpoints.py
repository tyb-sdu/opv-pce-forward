"""Reload trusted local checkpoints and compare predictions with a training run."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_manifest():
    with (ROOT / 'models/manifest.csv').open(encoding='utf-8') as stream:
        for item in csv.DictReader(stream):
            p = ROOT / item['path']
            with p.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != item['sha256']:
                    raise ValueError(f'Unexpected model file: {p.name}')
            yield p


def compare(label, actual, expected):
    pred = np.asarray(actual, dtype=float).ravel()
    known = np.asarray(expected, dtype=float).ravel()
    np.testing.assert_allclose(pred, known, rtol=0, atol=1e-8)
    print(f'{label:<38} n={len(known)}  max_error={np.max(abs(pred-known)):.2e}')


def check_holdout(hold, paths):
    tuning = hold / 'tuning' if (hold / 'tuning').exists() else hold / 'tuning_01'
    sys.path.insert(0, str(tuning))
    import refit

    _, test = refit.old.read_frames()
    reference = pd.read_csv(tuning / 'test_predictions.csv')
    np.testing.assert_array_equal(test.sample_id, reference.sample_id)
    ensemble = refit.frozen_choices()['ensemble']
    total = np.zeros(len(test))
    for p in paths:
        bundle = joblib.load(p)
        key = bundle['name']
        features = refit.transform(test, key, bundle['encoder'])
        pred = np.asarray(bundle['model'].predict(features), dtype=float).ravel()
        compare(key, pred, reference[key])
        total += ensemble[key] * pred
    compare('Blend', total, reference.Blend)


def check_graph(source, paths):
    import torch

    sys.path.insert(0, str(source))
    import run_chemprop as cp

    torch.set_num_threads(2)
    dims = source / ('dimensions' if (source / 'dimensions').exists() else 'dim_compare_01')
    unseen = source / ('unseen' if (source / 'unseen').exists() else 'unseen_both_dim_01')
    for p in paths:
        if p.suffix == '.pt':
            state = torch.load(p, map_location='cpu', weights_only=True)
            cp.HIDDEN_SIZE = int(state.get('compound_vector_dimensions', 128))
            size = state.get('network_context_dimensions', state.get('context_size'))
            net = cp.make_model(size)
            net.load_state_dict(state['state_dict'], strict=True)
            print(p.relative_to(ROOT), 'state_dict OK')
            del net
            continue

        bundle = joblib.load(p)
        variant = p.parent.name
        folder = variant.removeprefix('selected_')
        base = variant == 'base'
        if variant == 'chemprop128_lightgbm':
            frame = pd.read_pickle(source / 'process_and_flags.pkl')
            with np.load(source / 'inputs_and_split.npz', allow_pickle=False) as split:
                indices = split['b']
                expected = split['y'][indices]
            with np.load(source / 'chemprop_embeddings.npz', allow_pickle=False) as embeddings:
                vectors = embeddings['test']
            reference = pd.read_csv(ROOT / 'results/predictions/chemprop-lightgbm.csv.gz')
            np.testing.assert_allclose(expected, reference['pce'], rtol=0, atol=1e-12)
            context = bundle['context_transformer'].transform(frame.iloc[indices])
            features = np.column_stack((context, vectors[:, bundle['embedding_columns_used']]))
            matrix = pd.DataFrame(features, columns=bundle['feature_names'])
            compare('Chemprop 128 + LightGBM', bundle['model'].predict(matrix), reference['predicted_pce'])
            continue

        if 'unseen' in p.parts:
            ref = pd.read_csv(unseen / 'test_predictions.csv')
            frame = pd.read_pickle(unseen / 'context.pkl')
            indices = np.load(unseen / 'locked.npz')['b']
            if variant == 'morgan':
                vectors = np.load(unseen / 'morgan.npy')[indices].reshape(len(indices), -1)
                key = 'Morgan'
            else:
                vectors = np.load(unseen / folder / 'embeddings.npz')['test']
                key = variant
        else:
            frame = pd.read_pickle(source / 'process_and_flags.pkl')
            indices = np.load(source / 'inputs_and_split.npz')['b']
            if base:
                ref = pd.read_csv(source / 'test_predictions.csv')
                vectors = np.load(source / 'chemprop_embeddings.npz')['test']
                key = 'Chemprop_ExtraTrees'
            else:
                ref = pd.read_csv(dims / 'predictions.csv')
                vectors = np.load(dims / folder / 'embeddings.npz')['test']
                key = variant
        context = bundle['context_transformer'].transform(frame.iloc[indices])
        mask = bundle['embedding_columns_used']
        matrix = np.column_stack([context, vectors[:, mask]])
        bundle['model'].n_jobs = 2
        compare(str(p.parent.relative_to(ROOT)), bundle['model'].predict(matrix), ref[key])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('holdout', 'molecular'))
    parser.add_argument('run', type=Path, help='Trusted experiment directory with intermediate files')
    args = parser.parse_args()
    run = args.run.resolve()
    saved = list(read_manifest())
    if args.group == 'holdout':
        check_holdout(run, [p for p in saved if p.parent.name == 'holdout'])
    else:
        check_graph(run, [p for p in saved if p.parent.name != 'holdout'])
