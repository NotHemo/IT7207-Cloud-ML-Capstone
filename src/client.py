"""Workshop client: six raw readings in, predicted class and model version out.

  python -m src.client --type L --air 298.1 --process 308.6 --speed 1551 --torque 42.8 --wear 0
  python -m src.client --json reading.json

Readings are checked here, on the technician's machine, before anything is sent to AWS.
"""
import argparse
import sys

from src import common as c
from src import deploy
from src import preprocessing as p

FLAGS = dict(zip(("type", "air", "process", "speed", "torque", "wear"), p.RAW_FIELDS))


def predict_many(readings, cfg, state, runtime=None):
    """Validate, encode and send readings. Raises InvalidReading before any AWS call."""
    rows = [p.encode(r) for r in readings]
    manifest = c.read_json(c.ARTIFACTS / "manifest.json")
    if state["model_version"] != manifest["model_version"]:
        raise RuntimeError("The deployed model and the local manifest are different versions.")
    ranges = c.read_json(c.ARTIFACTS / "preprocessing.json")["training_ranges"]
    scores, ms = deploy.predict(cfg, state, rows, runtime)
    results = []
    for reading, score in zip(readings, scores):
        predicted = int(score >= manifest["threshold"])
        results.append({"predicted_class": predicted, "meaning": ["no failure", "failure"][predicted],
                        "score": score, "threshold": manifest["threshold"],
                        "model_version": manifest["model_version"], "round_trip_ms": round(ms, 1),
                        "warnings": p.range_warnings(reading, ranges)})
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="file holding one reading keyed by the CSV field names")
    for flag, field in FLAGS.items():
        ap.add_argument(f"--{flag}", help=field)
    args = ap.parse_args(argv)
    reading = c.read_json(args.json) if args.json else {
        field: getattr(args, flag) for flag, field in FLAGS.items() if getattr(args, flag) is not None}
    try:
        p.validate(reading)
    except p.InvalidReading as exc:
        print(f"REJECTED by the client, nothing sent to AWS: {exc}")
        sys.exit(2)
    print(c.json.dumps(predict_many([reading], c.load_config(), deploy.load_state())[0], indent=2))


if __name__ == "__main__":
    main()
