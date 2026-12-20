"""Delete only the resources this project recorded in its ledger, then verify."""
import argparse

from botocore.exceptions import ClientError

from src import common as c

ORDER = ["endpoint", "endpoint_config", "model", "training_job", "transform_job"]
FREE = ("model", "endpoint_config")  # definitions only; no instance runs, so no charge
ABSENT = ("could not find", "not found", "does not exist")


def remove(sm, kind, name):
    deletes = {"endpoint": lambda: sm.delete_endpoint(EndpointName=name),
               "endpoint_config": lambda: sm.delete_endpoint_config(EndpointConfigName=name),
               "model": lambda: sm.delete_model(ModelName=name)}
    # Jobs cannot be deleted and stop billing when they end; stop one that is still running.
    jobs = {"training_job": (lambda: sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"],
                             lambda: sm.stop_training_job(TrainingJobName=name)),
            "transform_job": (lambda: sm.describe_transform_job(TransformJobName=name)["TransformJobStatus"],
                              lambda: sm.stop_transform_job(TransformJobName=name))}
    try:
        if kind in deletes:
            deletes[kind]()
            return "deleted"
        status, stop = jobs[kind]
        if status() == "InProgress":
            stop()
            return "stopped"
        return "already finished"
    except ClientError as exc:
        if any(text in exc.response["Error"].get("Message", "").lower() for text in ABSENT):
            return "already absent"
        raise


def endpoint_alive(sm, name):
    try:
        return sm.describe_endpoint(EndpointName=name)["EndpointStatus"] != "Deleting"
    except ClientError as exc:
        if any(text in exc.response["Error"].get("Message", "").lower() for text in ABSENT):
            return False
        raise


def cleanup(cfg):
    sm = c.client("sagemaker", cfg)
    items = c.read_json(c.ledger_path()) if c.ledger_path().exists() else []
    failures = 0
    for item in sorted((i for i in items if not i["deleted"] and not i.get("retained")), key=lambda i: ORDER.index(i["kind"])):
        try:
            outcome = remove(sm, item["kind"], item["name"])
            item["deleted"], item["outcome"] = c.now(), outcome
        except ClientError as exc:  # keep going: one failure must not leave an endpoint billing
            code = exc.response["Error"].get("Code", "")
            if code.startswith("AccessDenied") and item["kind"] in FREE:
                item["retained"] = "delete not permitted by the sandbox role; this resource is not billed"
                outcome = f"kept ({code}); not billed"
            else:
                failures += 1
                outcome = f"FAILED {code}"
        c.log(f"cleanup {item['kind']} {item['name']}: {outcome}")
        c.write_json(c.ledger_path(), items)
    # Check each recorded endpoint by name: the sandbox role may not list endpoints.
    ours = [i["name"] for i in items if i["kind"] == "endpoint" and endpoint_alive(sm, i["name"])]
    c.log(f"project endpoints still running: {len(ours)}")
    if ours or failures:
        raise SystemExit("Cleanup is incomplete. Rerun it before ending the lab.")


def delete_s3(cfg):
    s3, prefix, removed = c.client("s3", cfg), f"{cfg['prefix']}/", 0
    while keys := s3.list_objects_v2(Bucket=cfg["bucket"], Prefix=prefix).get("Contents"):
        errors = s3.delete_objects(Bucket=cfg["bucket"],
                                   Delete={"Objects": [{"Key": k["Key"]} for k in keys]}).get("Errors")
        if errors:
            raise SystemExit(f"S3 refused {len(errors)} deletions: {errors[0].get('Code')}")
        removed += len(keys)
    c.log(f"deleted {removed} S3 objects under {prefix}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s3", action="store_true", help="also delete this project's S3 prefix, after export")
    args = ap.parse_args(argv)
    cfg = c.load_config()
    cleanup(cfg)
    if args.s3:
        delete_s3(cfg)


if __name__ == "__main__":
    main()
