"""Build Chemprop and process features for one training and test partition."""
import os
from pathlib import Path
import sys

import numpy as np

# Make the shared train/opv package available when running a script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from opv.data import context, encode
from opv.molecules import canonical


def features(split, device):
    from opv.encoder import embeddings

    train, test = encode(context(split.rows), split)
    z_train, z_test = embeddings(canonical(split.rows), train, split, device)
    return np.column_stack((train, z_train)), np.column_stack((test, z_test))
