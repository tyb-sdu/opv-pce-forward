"""004 | Chemprop and LinearRegression."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _features import features
from opv.cli import run


def predict(split, device):
    train, test = features(split, device)
    model = make_pipeline(
        StandardScaler(),
        LinearRegression(),
    )
    return model.fit(train, split.y_train).predict(test)


if __name__ == "__main__":
    run("004", predict, chemprop=True)
