"""Majority-class baseline: learn the most common TRAINING label, predict it every time."""
import pandas as pd

from src import common as c
from src.evaluate import metrics


def labels(split):
    return pd.read_csv(c.DATA / "processed" / f"{split}.csv", header=None)[0].astype(int)


def majority_class():
    return int(labels("train").mode()[0])


def main():
    y, majority = labels("validation"), majority_class()
    result = {"split": "validation", "always_predicts": majority, **metrics(y, [majority] * len(y))}
    c.public_result("baseline_validation.json", result)
    print(c.json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
