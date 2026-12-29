"""011 | Chemprop and decision tree regression."""
from sklearn.tree import DecisionTreeRegressor

from _features import features
from opv.cli import run
from opv.data import SEED


def predict(split, device):
    train, test = features(split, device)
    model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=SEED)
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("011", predict, chemprop=True)
