"""An in-memory AWS behind REAL boto3 clients, for rehearsing the pipeline offline.

boto3 still checks every request against the official API definitions; only the network call is
replaced. Nothing here produces assessment evidence.
"""
import io
import tarfile
from datetime import datetime, timedelta, timezone

import boto3
import numpy as np
import xgboost as xgb
from botocore.response import StreamingBody

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Reply:
    def __init__(self, status):
        self.status_code = status


class FakeAWS:
    def __init__(self):
        self.s3, self.jobs, self.models, self.configs, self.endpoints = {}, {}, {}, {}, {}
        self.transforms, self.invocations, self.calls = {}, [], []
        self.deny_model_delete = False

    def client(self, service, cfg):
        made = boto3.client(service, region_name=cfg["region"], aws_access_key_id="test",
                            aws_secret_access_key="test")
        made.meta.events.register("before-parameter-build.*.*", self._remember)
        made.meta.events.register("before-call.*.*", self._answer)
        return made

    def _remember(self, params, context, **_):
        context["api_params"] = params

    def _answer(self, model, context, **_):
        self.calls.append(model.name)
        try:
            return Reply(200), getattr(self, model.name)(**context["api_params"])
        except PermissionError:
            return Reply(400), {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"},
                                "ResponseMetadata": {"HTTPStatusCode": 400}}
        except KeyError as exc:
            return Reply(400), {"Error": {"Code": "ValidationException", "Message": f"Could not find {exc}"},
                                "ResponseMetadata": {"HTTPStatusCode": 400}}

    # S3
    def PutObject(self, Bucket, Key, Body, **_):
        self.s3[Key] = Body.read() if hasattr(Body, "read") else Body
        return {}

    def GetObject(self, Bucket, Key, **_):
        return {"Body": StreamingBody(io.BytesIO(self.s3[Key]), len(self.s3[Key]))}

    def ListObjectsV2(self, Bucket, Prefix, **_):
        return {"Contents": [{"Key": k} for k in self.s3 if k.startswith(Prefix)]}

    def DeleteObjects(self, Bucket, Delete, **_):
        for item in Delete["Objects"]:
            del self.s3[item["Key"]]
        return {}

    @staticmethod
    def _key(uri):
        return uri.split("/", 3)[3]

    # Training: fits locally with the submitted settings, stores model.tar.gz like the container does
    def CreateTrainingJob(self, **job):
        channel = {ch["ChannelName"]: self._key(ch["DataSource"]["S3DataSource"]["S3Uri"])
                   for ch in job["InputDataConfig"]}
        rows = np.loadtxt(io.BytesIO(self.s3[channel["train"] + "train.csv"]), delimiter=",")
        params = dict(job["HyperParameters"])
        rounds = int(params.pop("num_round"))
        booster = xgb.train(params, xgb.DMatrix(rows[:, 1:], rows[:, 0]), rounds)
        raw, buffer = bytes(booster.save_raw("ubj")), io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            info = tarfile.TarInfo("xgboost-model")
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        key = self._key(job["OutputDataConfig"]["S3OutputPath"]) + "model.tar.gz"
        self.s3[key] = buffer.getvalue()
        self.jobs[job["TrainingJobName"]] = {
            **job, "TrainingJobStatus": "Completed", "TrainingStartTime": T0,
            "TrainingEndTime": T0 + timedelta(seconds=60), "TrainingTimeInSeconds": 60,
            "BillableTimeInSeconds": 60, "ModelArtifacts": {"S3ModelArtifacts": f"s3://b/{key}"}}
        return {"TrainingJobArn": "x"}

    def DescribeTrainingJob(self, TrainingJobName):
        return self.jobs[TrainingJobName]

    # Hosting
    def CreateModel(self, **m):
        self.models[m["ModelName"]] = m
        return {}

    def DescribeModel(self, ModelName):
        return self.models[ModelName]

    def DeleteModel(self, ModelName):
        if self.deny_model_delete:
            raise PermissionError
        del self.models[ModelName]
        return {}

    def CreateEndpointConfig(self, **cfg):
        self.configs[cfg["EndpointConfigName"]] = cfg
        return {}

    def DeleteEndpointConfig(self, EndpointConfigName):
        del self.configs[EndpointConfigName]
        return {}

    def CreateEndpoint(self, EndpointName, EndpointConfigName):
        self.endpoints[EndpointName] = self.configs[EndpointConfigName]["ProductionVariants"][0]["ModelName"]
        return {}

    def DescribeEndpoint(self, EndpointName):
        self.endpoints[EndpointName]
        return {"EndpointName": EndpointName, "EndpointStatus": "InService"}

    def DeleteEndpoint(self, EndpointName):
        del self.endpoints[EndpointName]
        return {}

    def ListEndpoints(self, NameContains=""):
        return {"Endpoints": [{"EndpointName": e, "EndpointStatus": "InService"} for e in self.endpoints]}

    def _score(self, model_name, body):
        tar = io.BytesIO(self.s3[self._key(self.models[model_name]["PrimaryContainer"]["ModelDataUrl"])])
        booster = xgb.Booster()
        booster.load_model(bytearray(tarfile.open(fileobj=tar).extractfile("xgboost-model").read()))
        rows = np.array([line.split(",") for line in body.strip().split("\n")], dtype=float)
        return ("\n".join(map(str, booster.predict(xgb.DMatrix(rows)).tolist())) + "\n").encode()

    def InvokeEndpoint(self, EndpointName, Body, **_):
        text = Body if isinstance(Body, str) else Body.decode()
        self.invocations.append(text)
        out = self._score(self.endpoints[EndpointName], text)
        return {"Body": StreamingBody(io.BytesIO(out), len(out))}

    def CreateTransformJob(self, **job):
        key = self._key(job["TransformInput"]["DataSource"]["S3DataSource"]["S3Uri"])
        self.s3[self._key(job["TransformOutput"]["S3OutputPath"]) + "rows.csv.out"] = self._score(
            job["ModelName"], self.s3[key].decode())
        self.transforms[job["TransformJobName"]] = {
            "TransformJobStatus": "Completed", "CreationTime": T0, "TransformEndTime": T0 + timedelta(minutes=5)}
        return {}

    def DescribeTransformJob(self, TransformJobName):
        return self.transforms[TransformJobName]

    def DescribeLogStreams(self, **_):
        return {"logStreams": []}

    # Preflight
    def GetCallerIdentity(self, **_):
        return {"Arn": "arn:aws:sts::000000000000:assumed-role/test/user"}

    def GetRole(self, RoleName):
        return {"Role": {"Arn": f"arn:aws:iam::000000000000:role/{RoleName}"}}

    def ListBuckets(self, **_):
        return {"Buckets": [{"Name": "sagemaker-us-east-1-test"}]}

    def ListTrainingJobs(self, **_):
        return {"TrainingJobSummaries": []}

    def ListNotebookInstances(self, **_):
        return {"NotebookInstances": []}

    def ListServiceQuotas(self, **_):
        return {"Quotas": [{"QuotaName": "ml.m5.large for endpoint usage", "Value": 2.0}]}

    def DescribeNotebookInstance(self, NotebookInstanceName):
        return {"RoleArn": "arn:aws:iam::000000000000:role/notebook-role"}

    def DeleteObject(self, Bucket, Key, **_):
        del self.s3[Key]
        return {}
