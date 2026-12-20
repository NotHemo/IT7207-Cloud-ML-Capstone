"""Run six valid and four invalid cases, then the whole held-out set, through the deployed model."""
import argparse
import statistics

import numpy as np
import pandas as pd

from src import common as c
from src import deploy
from src import preprocessing as p
from src.client import predict_many

CHUNK = 500
TIMED_REQUESTS = 20


def run_cases(cfg, state, runtime=None):
    cases = c.read_json(c.ROOT / "examples" / "valid_readings.json")
    # One request per reading on an endpoint; one shared job in batch mode, where each job costs minutes.
    groups = [cases] if state["mode"] == "batch" else [[case] for case in cases]
    rows = []
    for group in groups:
        for case, out in zip(group, predict_many([g["reading"] for g in group], cfg, state, runtime)):
            rows.append({"case": case["case"], "row_index": case["row_index"],
                         "expected": "accepted; class 0 or 1 with model version",
                         "result": f"class {out['predicted_class']}, {out['model_version']}",
                         "score": out["score"], "predicted_class": out["predicted_class"],
                         "actual_class": case["actual_class"], "round_trip_ms": out["round_trip_ms"],
                         "checked_by": "client, then AWS",
                         "pass": out["predicted_class"] in (0, 1) and out["model_version"] == state["model_version"]})
    for case in c.read_json(c.ROOT / "examples" / "invalid_readings.json"):
        try:
            predict_many([case["reading"]], cfg, state, runtime)
            result, ok = "accepted", False
        except p.InvalidReading as exc:
            result, ok = f"rejected: {exc}", case["expected_error"] in str(exc)
        rows.append({"case": case["case"], "expected": f"rejected: {case['expected_error']}",
                     "result": result, "checked_by": "client only, no AWS call", "pass": ok})
    for row in rows:
        c.log(f"{'PASS' if row['pass'] else 'FAIL'}  {row['case']}: {row['result']}")
    return pd.DataFrame(rows).astype({"row_index": "Int64", "predicted_class": "Int64", "actual_class": "Int64"})


def run_test_set(cfg, state, runtime=None):
    features = np.loadtxt(c.DATA / "processed" / "test_features.csv", delimiter=",").tolist()
    index = pd.read_csv(c.DATA / "processed" / "test_raw.csv")["row_index"]
    threshold = c.read_json(c.ARTIFACTS / "manifest.json")["threshold"]
    size = CHUNK if state["mode"] == "endpoint" else len(features)
    scores, total = [], 0.0
    for i in range(0, len(features), size):
        part, ms = deploy.predict(cfg, state, features[i:i + size], runtime)
        scores += part
        total += ms
    frame = pd.DataFrame({"row_index": index, "score": scores,
                          "predicted_class": [int(s >= threshold) for s in scores],
                          "model_version": state["model_version"]})
    frame.to_csv(c.RESULTS / "cloud_test_predictions.csv", index=False)  # saved before any scoring
    c.log(f"held-out set: {len(frame)} predictions returned by {state['mode']} in {total:.0f} ms")
    timing = {"mode": state["mode"], "instance_type": state["instance_type"], "records": len(frame),
              "total_ms": round(total, 1), "startup_seconds": state.get("startup_seconds")}
    if state["mode"] == "endpoint":
        single = [deploy.predict(cfg, state, [features[i]], runtime)[1] for i in range(TIMED_REQUESTS)]
        timing["single_request_ms"] = {"requests": len(single), "median": round(statistics.median(single), 1),
                                       "min": round(min(single), 1), "max": round(max(single), 1),
                                       "all": [round(s, 1) for s in single]}
        timing["note"] = "Round trips measured from the client, so they include the network."
    c.public_result("inference_timing.json", timing)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    c.add_billable_flag(ap)
    args = ap.parse_args(argv)
    cfg, state = c.load_config(), deploy.load_state()
    if state["mode"] == "batch":
        c.require_billable(args)  # batch mode starts new jobs; an endpoint is already running
    runtime = c.client("sagemaker-runtime", cfg)
    cases = run_cases(cfg, state, runtime)
    cases.to_csv(c.RESULTS / "case_results.csv", index=False)
    run_test_set(cfg, state, runtime)
    if not cases["pass"].all():
        raise SystemExit("At least one case failed; see results/case_results.csv")


if __name__ == "__main__":
    main()
