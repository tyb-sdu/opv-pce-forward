"""S053 | Chemprop 128 + 128, process variables and polymer flags."""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd

from opv.boost import lightgbm
from opv.cli import run
from opv.data import context, encode
from opv.molecules import canonical


def predict(split, device):
    from opv.encoder import embeddings

    train, test = encode(context(split.rows), split)
    z_train, z_test = embeddings(canonical(split.rows), train, split, device)
    names = [f"feature_{i:03d}" for i in range(train.shape[1] + z_train.shape[1])]
    x = pd.DataFrame(np.column_stack((train, z_train)), columns=names)
    query = pd.DataFrame(np.column_stack((test, z_test)), columns=names)
    return lightgbm(threads=4).fit(x, split.y_train).predict(query)


if __name__ == "__main__":
    run("S053", predict, chemprop=True)
