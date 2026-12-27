"""S005 | CDK path-8 fingerprints and CatBoost."""
from opv.boost import catboost
from opv.cli import run
from opv.data import CATEGORICAL
from opv.fingerprints import native
from opv.cdk import cdk


def predict(split):
    train, test = native(split, cdk)
    model = catboost()
    model.fit(train, split.y_train, cat_features=CATEGORICAL)
    return model.predict(test)


if __name__ == "__main__":
    run("S005", predict)
