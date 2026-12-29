"""004 | Chemprop and HuberRegressor."""
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _features import features
from opv.cli import run


def predict(split, device):
    train, test = features(split, device)
    model = make_pipeline(
        StandardScaler(),
        HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=300),
    )
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("004", predict, chemprop=True)
