"""Paths, config, evidence logging and AWS clients shared by every script."""
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"      # public-safe outputs only
ARTIFACTS = ROOT / "artifacts"  # saved model package
# Private evidence lives outside the Git repository when the parent folder has one.
EVIDENCE = Path(os.environ.get("CAPSTONE_EVIDENCE") or (
    ROOT.parent / "Evidence" if (ROOT.parent / "Evidence").is_dir() else ROOT / "evidence_private"))

POLL_SECONDS = 15
PRIVATE = re.compile(r"\b\d{12}\b|arn:aws|AKIA|ASIA")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    return path


def public_result(name, obj):
    """Write to results/, refusing anything that looks like an account ID, ARN or key."""
    if PRIVATE.search(json.dumps(obj, default=str)):
        raise ValueError(f"{name} contains account details; write it to private evidence instead")
    return write_json(RESULTS / name, obj)


def private_evidence(name, obj):
    return write_json(EVIDENCE / "aws_logs" / name, obj)


def log(message):
    """Print a line and append it to the private, timestamped session log."""
    line = f"{now()}  {message}"
    print(line, flush=True)
    path = EVIDENCE / "aws_logs" / "session.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_config():
    path = ROOT / "config.local.json"
    if not path.exists():
        sys.exit("config.local.json is missing. Run: python -m src.preflight --write-config")
    cfg = read_json(path)
    unset = [k for k, v in cfg.items() if str(v).startswith("REPLACE_")]
    if unset:
        sys.exit(f"config.local.json still has placeholders: {unset}")
    return cfg


def client(service, cfg):
    import boto3
    return boto3.client(service, region_name=cfg["region"])


def add_billable_flag(parser):
    parser.add_argument("--confirm-billable", action="store_true",
                        help="required: confirms the sandbox budget was checked and charges are approved")


def require_billable(args):
    if not args.confirm_billable:
        sys.exit("This step creates billable AWS resources. Check the remaining sandbox budget, "
                 "then rerun with --confirm-billable.")


def put_file(s3, bucket, key, path):
    s3.put_object(Bucket=bucket, Key=key, Body=Path(path).read_bytes())
    return f"s3://{bucket}/{key}"


def get_file(s3, uri, path):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    return path


def wait_for(describe, status_key, good, label, timeout_s):
    """Poll until status is `good`; stop on failure or timeout, never loop forever."""
    start, last = time.monotonic(), None
    while True:
        desc = describe()
        status = desc[status_key]
        if status != last:
            log(f"{label}: {status}")
            last = status
        if status == good:
            return desc
        if status in ("Failed", "Stopped", "OutOfService"):
            raise RuntimeError(f"{label} ended as {status}: {desc.get('FailureReason', 'no reason given')}")
        if time.monotonic() - start > timeout_s:
            raise TimeoutError(f"{label} still {status} after {timeout_s}s")
        time.sleep(POLL_SECONDS)


def ledger_path():
    return EVIDENCE / "aws_logs" / "resource_ledger.json"


def ledger_add(kind, name):
    """Record a resource BEFORE creating it, so cleanup can always find it."""
    items = read_json(ledger_path()) if ledger_path().exists() else []
    items.append({"kind": kind, "name": name, "created": now(), "deleted": None})
    write_json(ledger_path(), items)
