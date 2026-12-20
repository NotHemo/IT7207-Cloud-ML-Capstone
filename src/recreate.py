"""Delete the deployment, rebuild it from the saved model package and predict again."""
import argparse

import pandas as pd

from src import common as c
from src import deploy
from src.cleanup import cleanup
from src.run_cloud_tests import run_cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    c.add_billable_flag(ap)
    args = ap.parse_args(argv)
    c.require_billable(args)
    cfg, old = c.load_config(), deploy.load_state()
    before = pd.read_csv(c.RESULTS / "case_results.csv").dropna(subset=["row_index"])
    cleanup(cfg)
    c.log(f"old deployment removed; rebuilding {old['model_version']} from artifacts/model.tar.gz")
    new = deploy.deploy(cfg, old["mode"])
    after = run_cases(cfg, new).dropna(subset=["row_index"])
    if len(after) != len(before):
        raise SystemExit("The recreated deployment returned a different number of cases.")
    diff = [abs(a - b) for a, b in zip(before["score"], after["score"])]
    same = before["predicted_class"].astype(int).tolist() == after["predicted_class"].astype(int).tolist()
    c.public_result("recreation.json", {
        "recreated_utc": c.now(), "model_version": new["model_version"], "mode": new["mode"],
        "new_deployment": new["name"] != old["name"], "startup_seconds": new.get("startup_seconds"),
        "cases_compared": len(diff), "classes_identical": same, "max_abs_score_difference": max(diff)})
    c.log(f"recreated deployment: classes identical={same}, max score difference={max(diff)}")
    if not same:
        raise SystemExit("Recreated deployment disagrees with the original; investigate before submitting.")


if __name__ == "__main__":
    main()
