"""S019 | Morgan fingerprints and LightGBM with native categorical features."""
from opv.boost import lightgbm
from opv.cli import run
from opv.data import CATEGORICAL
from opv.fingerprints import native
from opv.molecules import morgan


def predict(split):
    train, test = native(split, morgan, categorical=True)
    model = lightgbm(threads=2)
    model.fit(train, split.y_train, categorical_feature=CATEGORICAL)
    return model.predict(test)


if __name__ == "__main__":
    run("S019", predict)
