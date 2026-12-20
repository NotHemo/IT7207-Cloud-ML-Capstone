"""Create a SageMaker model from the saved artifact and serve it.

--mode endpoint  short-lived real-time endpoint (default)
--mode batch     model only; each prediction call runs a Batch Transform job
"""
import argparse
import re
import time

from src import common as c
from src.preprocessing import to_csv


def state_path():
    return c.EVIDENCE / "aws_logs" / "deployment.json"


def load_state():
    if not state_path().exists():
        raise SystemExit("Nothing is deployed. Run: python -m src.deploy --confirm-billable")
    return c.read_json(state_path())


def deploy(cfg, mode="endpoint"):
    sm, s3 = c.client("sagemaker", cfg), c.client("s3", cfg)
    manifest = c.read_json(c.ARTIFACTS / "manifest.json")
    tar = c.ARTIFACTS / "model.tar.gz"
    if c.sha256(tar) != manifest["model_tar_sha256"]:
        raise SystemExit("model.tar.gz does not match the frozen manifest.")
    version = manifest["model_version"]
    uri = c.put_file(s3, cfg["bucket"], f"{cfg['prefix']}/release/{version}/model.tar.gz", tar)
    name = f"{cfg['prefix']}-{c.datetime.now(c.timezone.utc):%m%d-%H%M%S}"

    c.ledger_add("model", name)
    sm.create_model(ModelName=name, ExecutionRoleArn=cfg["execution_role"],
                    PrimaryContainer={"Image": cfg["image_uri"], "ModelDataUrl": uri})
    state = {"mode": mode, "name": name, "model_version": version, "model_data": uri,
             "instance_type": cfg["inference_instance_type"], "created": c.now()}
    c.log(f"SageMaker model created: {name} from {version}")
    if mode == "endpoint":
        begin = time.monotonic()
        c.ledger_add("endpoint_config", name)
        sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[{
            "VariantName": "main", "ModelName": name, "InitialInstanceCount": 1,
            "InstanceType": cfg["inference_instance_type"]}])
        c.ledger_add("endpoint", name)
        sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
        desc = c.wait_for(lambda: sm.describe_endpoint(EndpointName=name), "EndpointStatus", "InService",
                          f"endpoint {name}", 1200)
        state["startup_seconds"] = round(time.monotonic() - begin, 1)
        c.private_evidence(f"endpoint_{name}.json", desc)
    c.private_evidence(f"model_{name}.json", sm.describe_model(ModelName=name))
    c.write_json(state_path(), state)
    return state


def parse_scores(body, expected):
    scores = [float(v) for v in re.split(r"[,\s]+", body.strip()) if v]
    if len(scores) != expected:
        raise RuntimeError(f"expected {expected} scores, got {len(scores)}")
    return scores


def endpoint_scores(runtime, state, csv_body, expected):
    start = time.perf_counter()
    response = runtime.invoke_endpoint(EndpointName=state["name"], ContentType="text/csv", Accept="text/csv",
                                       Body=csv_body.rstrip("\n"))
    body = response["Body"].read().decode()
    return parse_scores(body, expected), (time.perf_counter() - start) * 1000


def batch_scores(cfg, state, csv_body, expected):
    sm, s3 = c.client("sagemaker", cfg), c.client("s3", cfg)
    job = f"{cfg['prefix']}-bt-{c.datetime.now(c.timezone.utc):%m%d-%H%M%S}"
    base = f"{cfg['prefix']}/batch/{job}"
    s3.put_object(Bucket=cfg["bucket"], Key=f"{base}/input/rows.csv", Body=csv_body.encode())
    c.ledger_add("transform_job", job)
    sm.create_transform_job(
        TransformJobName=job, ModelName=state["name"],
        TransformInput={"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                                                        "S3Uri": f"s3://{cfg['bucket']}/{base}/input/rows.csv"}},
                        "ContentType": "text/csv", "SplitType": "Line"},
        TransformOutput={"S3OutputPath": f"s3://{cfg['bucket']}/{base}/output/", "Accept": "text/csv",
                         "AssembleWith": "Line"},
        TransformResources={"InstanceType": cfg["inference_instance_type"], "InstanceCount": 1})
    desc = c.wait_for(lambda: sm.describe_transform_job(TransformJobName=job), "TransformJobStatus", "Completed",
                      f"batch transform {job}", 1800)
    c.private_evidence(f"transform_{job}.json", desc)
    out = c.get_file(s3, f"s3://{cfg['bucket']}/{base}/output/rows.csv.out", c.EVIDENCE / "aws_logs" / f"{job}.out")
    total = (desc["TransformEndTime"] - desc["CreationTime"]).total_seconds() * 1000
    return parse_scores(out.read_text(), expected), total


def predict(cfg, state, rows, runtime=None):
    """Send encoded rows to the deployed model. Returns (scores, milliseconds)."""
    body = to_csv(rows)
    if state["mode"] == "batch":
        return batch_scores(cfg, state, body, len(rows))
    return endpoint_scores(runtime or c.client("sagemaker-runtime", cfg), state, body, len(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["endpoint", "batch"], default="endpoint")
    c.add_billable_flag(ap)
    args = ap.parse_args(argv)
    c.require_billable(args)
    deploy(c.load_config(), args.mode)


if __name__ == "__main__":
    main()
