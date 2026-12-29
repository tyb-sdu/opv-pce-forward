"""001 | Chemprop and LightGBM."""
import pandas as pd

from _features import features
from opv.boost import lightgbm
from opv.cli import run


def predict(split, device):
    train, test = features(split, device)
    names = [f"feature_{i:03d}" for i in range(train.shape[1])]
    x = pd.DataFrame(train, columns=names)
    query = pd.DataFrame(test, columns=names)
    return lightgbm(threads=4).fit(x, split.y_train).predict(query)


if __name__ == "__main__":
    run("001", predict, chemprop=True)
