"""Compare two thresholds on VALIDATION data only, then freeze the model package."""
import platform
import time

import numpy as np
import xgboost as xgb

from src import common as c
from src.baseline import labels, majority_class
from src.evaluate import metrics

ORIGINAL, CHANGED = 0.50, 0.30  # both fixed before any result was seen
REASON = ("A missed failure is assumed to cost the workshop more than an extra inspection, and failures are "
          "only 3.4% of records, so a lower threshold may catch more of them. It reuses the same saved model, "
          "so any difference comes from the threshold alone and no second training job is paid for.")
RULE = "Keep the threshold with the higher validation F1 for class 1; if tied, the higher recall."


def load_model():
    """Load the saved booster. Nothing is trained here."""
    booster = xgb.Booster()
    booster.load_model(bytearray((c.ARTIFACTS / "xgboost-model").read_bytes()))
    return booster


def score(booster, csv_path, label):
    rows = np.loadtxt(csv_path, delimiter=",", ndmin=2)
    return booster.predict(xgb.DMatrix(rows[:, 1:] if label else rows))


def main():
    y, booster, majority = labels("validation"), load_model(), majority_class()
    options = {}
    for name, threshold in (("original", ORIGINAL), ("changed", CHANGED)):
        start = time.perf_counter()
        scores = score(booster, c.DATA / "processed" / "validation.csv", label=True)
        predicted = (scores >= threshold).astype(int)
        ms = round((time.perf_counter() - start) * 1000, 1)
        options[name] = {"threshold": threshold, **metrics(y, predicted), "load_and_score_ms": ms}
    best = max(options.values(), key=lambda m: (m["f1"], m["recall"]))
    c.public_result("validation_comparison.json", {
        "split": "validation", "reason_for_change": REASON, "selection_rule": RULE,
        "majority_baseline": {"always_predicts": majority, **metrics(y, [majority] * len(y))},
        **options, "selected_threshold": best["threshold"]})

    training = c.read_json(c.ARTIFACTS / "training.json")
    digest = c.sha256(c.ARTIFACTS / "model.tar.gz")
    if digest != training["model_tar_sha256"]:
        raise SystemExit("model.tar.gz is not the file the training job produced.")
    manifest = {
        "model_version": f"v1-{digest[:8]}", "threshold": best["threshold"],
        "decision_rule": "class 1 when score >= threshold",
        "score_meaning": "uncalibrated model output between 0 and 1; not a probability of failure",
        "model_tar_sha256": digest, "booster_sha256": c.sha256(c.ARTIFACTS / "xgboost-model"),
        "preprocessing_sha256": c.sha256(c.ARTIFACTS / "preprocessing.json"),
        "dataset_sha256": c.read_json(c.RESULTS / "data_summary.json")["source"]["csv_sha256"],
        "container": training["image"], "hyperparameters": training["hyperparameters"],
        "local_versions": {"python": platform.python_version(), "xgboost": xgb.__version__,
                           "numpy": np.__version__},
        "frozen_utc": c.now()}
    c.write_json(c.ARTIFACTS / "manifest.json", manifest)
    print(c.json.dumps({"options": options, "selected": manifest["model_version"],
                        "threshold": best["threshold"]}, indent=2))


if __name__ == "__main__":
    main()
