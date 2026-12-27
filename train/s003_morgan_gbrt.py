"""S003 | Morgan fingerprints and gradient boosting."""
from sklearn.ensemble import GradientBoostingRegressor

from opv.cli import run
from opv.data import SEED
from opv.fingerprints import encoded
from opv.molecules import morgan


def predict(split):
    train, test = encoded(split, morgan, parse_flags=True)
    model = GradientBoostingRegressor(
        n_estimators=240, learning_rate=0.06, max_depth=3, min_samples_leaf=4,
        max_features=0.4, random_state=SEED,
    )
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("S003", predict)
