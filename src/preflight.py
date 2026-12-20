"""Read-only AWS checks before anything billable. Creates nothing in AWS.

--write-config saves the discovered role, bucket and image to the git-ignored config.local.json.
"""
import argparse

from src import common as c

IMAGE_VERSION = "3.0-5"  # newest version listed in the SageMaker XGBoost guide, checked 20 Dec 2026
REGISTRY = {"us-east-1": "683313688378", "us-west-2": "246618743249"}  # from aws/sagemaker-python-sdk
INSTANCE = "ml.m5.large"


def check(report, name, call):
    try:
        report[name] = call()
        print(f"ok      {name}")
    except Exception as exc:  # every check must run even when an earlier one is denied
        report[name] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"FAILED  {name}: {type(exc).__name__}: {str(exc)[:160]}")
    return report[name]


def quotas(cfg):
    wanted = {f"{INSTANCE} for {use}" for use in
              ("training job usage", "endpoint usage", "transform job usage")}
    pages = c.client("service-quotas", cfg).get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker")
    return {q["QuotaName"]: q["Value"] for page in pages for q in page["Quotas"] if q["QuotaName"] in wanted}


def s3_round_trip(cfg, bucket):
    s3, key = c.client("s3", cfg), "it7207-capstone/preflight.txt"
    s3.put_object(Bucket=bucket, Key=key, Body=b"preflight")
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    s3.delete_object(Bucket=bucket, Key=key)
    return body == b"preflight"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default="us-east-1", choices=REGISTRY)
    ap.add_argument("--role-name", default="LabRole")
    ap.add_argument("--bucket", help="approved bucket; default is an existing sagemaker-* bucket")
    ap.add_argument("--notebook", help="read the execution role from this notebook instance when IAM is closed")
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args(argv)
    cfg, report = {"region": args.region}, {"checked": c.now(), "region": args.region}
    sm = c.client("sagemaker", cfg)

    check(report, "identity", lambda: c.client("sts", cfg).get_caller_identity()["Arn"])
    role = check(report, "execution_role",
                 lambda: c.client("iam", cfg).get_role(RoleName=args.role_name)["Role"]["Arn"])
    if not isinstance(role, str) and args.notebook:
        role = check(report, "execution_role_from_notebook",
                     lambda: sm.describe_notebook_instance(NotebookInstanceName=args.notebook)["RoleArn"])
    buckets = check(report, "buckets",
                    lambda: [b["Name"] for b in c.client("s3", cfg).list_buckets()["Buckets"]])
    running = check(report, "existing_endpoints",
                    lambda: [e["EndpointName"] for e in sm.list_endpoints()["Endpoints"]])
    check(report, "recent_training_jobs",
          lambda: [j["TrainingJobName"] for j in sm.list_training_jobs(MaxResults=5)["TrainingJobSummaries"]])
    check(report, "notebook_instances",
          lambda: {n["NotebookInstanceName"]: n["NotebookInstanceStatus"]
                   for n in sm.list_notebook_instances()["NotebookInstances"]})
    check(report, "quotas", lambda: quotas(cfg))
    if args.bucket:
        check(report, "s3_write_read_delete", lambda: s3_round_trip(cfg, args.bucket))
    c.private_evidence("preflight.json", report)
    print(f"Quotas: {report['quotas']}")
    if isinstance(running, list) and running:
        print(f"WARNING: {len(running)} endpoint(s) already exist and may be billing.")

    if args.write_config:
        found = [b for b in buckets if b.startswith("sagemaker-")] if isinstance(buckets, list) else []
        c.write_json(c.ROOT / "config.local.json", {
            "region": args.region,
            "bucket": args.bucket or (found[0] if found else "REPLACE_WITH_APPROVED_BUCKET"),
            "prefix": "it7207-capstone",
            "execution_role": role if isinstance(role, str) else "REPLACE_WITH_APPROVED_ROLE",
            "training_instance_type": INSTANCE, "inference_instance_type": INSTANCE,
            "image_uri": f"{REGISTRY[args.region]}.dkr.ecr.{args.region}.amazonaws.com/sagemaker-xgboost:{IMAGE_VERSION}",
        })
        print("Wrote config.local.json (git-ignored).")


if __name__ == "__main__":
    main()
