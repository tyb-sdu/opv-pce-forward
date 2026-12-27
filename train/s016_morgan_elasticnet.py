"""S016 | Morgan fingerprints and Elastic Net."""
from opv.cli import run
from opv.fingerprints import elastic_net
from opv.molecules import morgan


def predict(split):
    return elastic_net(split, morgan)


if __name__ == "__main__":
    run("S016", predict)
