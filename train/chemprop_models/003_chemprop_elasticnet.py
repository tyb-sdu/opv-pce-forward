"""003 | Chemprop and ElasticNet."""
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _features import features
from opv.cli import run
from opv.data import SEED


def predict(split, device):
    train, test = features(split, device)
    model = make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=SEED),
    )
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("003", predict, chemprop=True)
