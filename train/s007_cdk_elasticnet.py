"""S007 | CDK path-8 fingerprints and Elastic Net."""
from opv.cli import run
from opv.fingerprints import elastic_net
from opv.cdk import cdk


def predict(split):
    return elastic_net(split, cdk)


if __name__ == "__main__":
    run("S007", predict)
