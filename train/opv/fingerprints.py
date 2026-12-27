"""Preserve the original feature order for each estimator."""
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from .data import CATEGORICAL, context, encode


def varying(split, fingerprint):
    bits = fingerprint(split.rows)
    keep = np.ptp(bits[split.train], axis=0) != 0
    return bits[:, keep]


def native(split, fingerprint, *, categorical=False):
    bits = varying(split, fingerprint)
    columns = [f"bit_{i}" for i in range(bits.shape[1])]
    frame = pd.concat([context(split.rows), pd.DataFrame(bits, columns=columns)], axis=1)
    train = frame.iloc[split.train].reset_index(drop=True)
    test = frame.iloc[split.test].reset_index(drop=True)
    if categorical:
        for col in CATEGORICAL:
            levels = sorted(train[col].unique())
            train[col] = pd.Categorical(train[col], categories=levels)
            test[col] = pd.Categorical(test[col], categories=levels)
    return train, test


def encoded(split, fingerprint, *, parse_flags=False):
    frame = context(split.rows)
    if parse_flags:
        # GBRT included these two positions even when every molecule parsed.
        frame = frame.assign(donor_missing=0, acceptor_missing=0)
    train, test = encode(frame, split)
    bits = varying(split, fingerprint)
    return (np.column_stack((train, bits[split.train])),
            np.column_stack((test, bits[split.test])))


def elastic_net(split, fingerprint):
    train, test = encoded(split, fingerprint)
    model = ElasticNet(alpha=0.25, l1_ratio=0.025, max_iter=10000)
    return model.fit(train, split.y_train).predict(test)
