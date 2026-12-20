"""Run one small SageMaker training job and download its saved model."""
import argparse
import tarfile

from src import common as c

# Fixed before any validation result was seen. Small trees and a low learning rate suit 7,000 rows.
HYPERPARAMETERS = {"objective": "binary:logistic", "num_round": "150", "max_depth": "5", "eta": "0.1",
                   "subsample": "0.8", "eval_metric": "logloss", "seed": "42"}
MAX_TRAIN_SECONDS = 900


def start(cfg, sm, s3):
    job = f"{cfg['prefix']}-{c.datetime.now(c.timezone.utc):%m%d-%H%M%S}"
    base = f"{cfg['prefix']}/training/{job}"
    channels = []
    for name in ("train", "validation"):
        c.put_file(s3, cfg["bucket"], f"{base}/input/{name}/{name}.csv", c.DATA / "processed" / f"{name}.csv")
        channels.append({"ChannelName": name, "ContentType": "text/csv", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{cfg['bucket']}/{base}/input/{name}/",
            "S3DataDistributionType": "FullyReplicated"}}})
    c.ledger_add("training_job", job)
    sm.create_training_job(
        TrainingJobName=job, RoleArn=cfg["execution_role"], HyperParameters=HYPERPARAMETERS,
        AlgorithmSpecification={"TrainingImage": cfg["image_uri"], "TrainingInputMode": "File"},
        InputDataConfig=channels,
        OutputDataConfig={"S3OutputPath": f"s3://{cfg['bucket']}/{base}/output/"},
        ResourceConfig={"InstanceType": cfg["training_instance_type"], "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": MAX_TRAIN_SECONDS})
    c.log(f"training job created: {job}")
    return job


def save_logs(cfg, job):
    try:
        logs, group = c.client("logs", cfg), "/aws/sagemaker/TrainingJobs"
        stream = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=job)["logStreams"][0]
        events = logs.get_log_events(logGroupName=group, logStreamName=stream["logStreamName"],
                                     startFromHead=True)["events"]
        path = c.EVIDENCE / "aws_logs" / "training_cloudwatch.log"
        path.write_text("\n".join(e["message"] for e in events), encoding="utf-8")
        c.log(f"saved {len(events)} CloudWatch log lines")
    except Exception as exc:  # logs are supporting evidence; the model is already downloaded
        c.log(f"CloudWatch logs unavailable: {type(exc).__name__}")


def collect(cfg, job, sm, s3):
    desc = c.wait_for(lambda: sm.describe_training_job(TrainingJobName=job), "TrainingJobStatus",
                      "Completed", f"training {job}", MAX_TRAIN_SECONDS + 900)
    c.private_evidence("training_job.json", desc)
    tar = c.get_file(s3, desc["ModelArtifacts"]["S3ModelArtifacts"], c.ARTIFACTS / "model.tar.gz")
    with tarfile.open(tar) as archive:  # read the one expected member; never extractall
        (c.ARTIFACTS / "xgboost-model").write_bytes(archive.extractfile("xgboost-model").read())
    c.write_json(c.ARTIFACTS / "training.json", {
        "source": "SageMaker training job", "job_name": job, "status": desc["TrainingJobStatus"],
        "image": desc["AlgorithmSpecification"]["TrainingImage"].split("/")[-1],
        "instance_type": desc["ResourceConfig"]["InstanceType"], "instance_count": 1,
        "hyperparameters": desc["HyperParameters"],
        "started": desc["TrainingStartTime"], "ended": desc["TrainingEndTime"],
        "training_seconds": desc.get("TrainingTimeInSeconds"),
        "billable_seconds": desc.get("BillableTimeInSeconds"),
        "final_metrics": {m["MetricName"]: m["Value"] for m in desc.get("FinalMetricDataList", [])},
        "model_tar_bytes": tar.stat().st_size, "model_tar_sha256": c.sha256(tar)})
    c.log(f"model saved: {tar.stat().st_size} bytes, sha256 {c.sha256(tar)}")
    save_logs(cfg, job)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", help="collect an existing job instead of starting (and paying for) another")
    c.add_billable_flag(ap)
    args = ap.parse_args(argv)
    if not args.job:
        c.require_billable(args)
    cfg = c.load_config()
    sm, s3 = c.client("sagemaker", cfg), c.client("s3", cfg)
    collect(cfg, args.job or start(cfg, sm, s3), sm, s3)


if __name__ == "__main__":
    main()
