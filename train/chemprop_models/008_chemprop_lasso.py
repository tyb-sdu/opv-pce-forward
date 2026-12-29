"""008 | Chemprop and Lasso."""
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _features import features
from opv.cli import run
from opv.data import SEED


def predict(split, device):
    train, test = features(split, device)
    model = make_pipeline(
        StandardScaler(),
        Lasso(alpha=0.01, max_iter=10000, random_state=SEED),
    )
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("008", predict, chemprop=True)
