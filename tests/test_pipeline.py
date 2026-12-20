"""Rehearse the whole cloud workflow offline, in endpoint and batch mode.

Validation rows stand in for the test set, so rehearsals never reveal held-out performance.
"""
import shutil

import pandas as pd
import pytest

from src import (baseline, cleanup, client, common as c, deploy, evaluate, preflight, prepare,
                 preprocessing as p, recreate, run_cloud_tests, select_model, train)
from tests.fake_aws import FakeAWS

PREPARED = (c.DATA / "raw" / "ai4i2020.csv").exists()
BILL = ["--confirm-billable"]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    if not PREPARED:
        pytest.skip("run python -m src.prepare first")
    for name in ("data", "results", "artifacts", "evidence", "examples"):
        (tmp_path / name).mkdir()
    shutil.copytree(c.DATA / "raw", tmp_path / "data" / "raw")
    monkeypatch.setattr(c, "ROOT", tmp_path)
    for attr, name in (("DATA", "data"), ("RESULTS", "results"), ("ARTIFACTS", "artifacts"), ("EVIDENCE", "evidence")):
        monkeypatch.setattr(c, attr, tmp_path / name)
    monkeypatch.setattr(c, "POLL_SECONDS", 0)
    real_split = prepare.split

    def rehearsal_split(df):
        parts = real_split(df)
        return {**parts, "test": parts["validation"]}

    monkeypatch.setattr(prepare, "split", rehearsal_split)
    aws = FakeAWS()
    monkeypatch.setattr(c, "client", aws.client)
    prepare.main()
    preflight.main(["--write-config"])
    return aws


@pytest.mark.parametrize("mode", ["endpoint", "batch"])
def test_full_workflow(workspace, mode):
    aws = workspace
    baseline.main()
    train.main(BILL)
    select_model.main()
    deploy.main(["--mode", mode, *BILL])
    run_cloud_tests.main(BILL)
    evaluate.main()

    cases = pd.read_csv(c.RESULTS / "case_results.csv")
    assert len(cases) == 10 and cases["pass"].all()
    assert set(cases["actual_class"].dropna()) == {0, 1}
    result = c.read_json(c.RESULTS / "evaluation.json")
    assert result["records"] == 1500
    assert result["consistency"]["class_mismatches"] == 0
    assert result["consistency"]["max_abs_score_difference"] < 1e-6
    assert result["deployed_model"]["f1"] > result["majority_baseline"]["f1"] == 0
    assert len(pd.read_csv(c.RESULTS / "consistency_six_cases.csv")) == 6
    if mode == "endpoint":
        assert all(len(line.split(",")) == len(p.FEATURES) for body in aws.invocations for line in body.split("\n"))

    first = deploy.load_state()["name"]
    deploy_time = c.datetime

    class Later(deploy_time):  # resource names use seconds; a real redeploy is always later
        @classmethod
        def now(cls, tz=None):
            return deploy_time.now(tz).replace(year=2030, month=1)

    c.datetime = Later
    try:
        recreate.main(BILL)
    finally:
        c.datetime = deploy_time
    again = c.read_json(c.RESULTS / "recreation.json")
    assert again["classes_identical"] and again["new_deployment"] and first not in aws.models

    cleanup.main(["--s3"])
    assert not (aws.endpoints or aws.models or aws.configs or aws.s3)
    assert all(item["deleted"] for item in c.read_json(c.ledger_path()))
    cleanup.main([])  # safe to run twice


def test_billable_steps_need_confirmation(workspace):
    aws = workspace
    aws.calls.clear()
    for step in (train.main, deploy.main, recreate.main):
        with pytest.raises(SystemExit, match="confirm-billable"):
            step([])
    assert aws.calls == []


def test_client_rejects_before_calling_aws(workspace, capsys):
    aws = workspace
    aws.calls.clear()
    with pytest.raises(SystemExit) as stop:
        client.main(["--type", "X", "--air", "298", "--process", "308", "--speed", "1500", "--torque", "40", "--wear", "0"])
    assert stop.value.code == 2 and "REJECTED" in capsys.readouterr().out
    assert aws.calls == []


def test_misaligned_predictions_are_refused(workspace):
    train.main(BILL)
    select_model.main()
    deploy.main(BILL)
    run_cloud_tests.main([])
    path = c.RESULTS / "cloud_test_predictions.csv"
    pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
    with pytest.raises(SystemExit, match="line up"):
        evaluate.main()


def test_cleanup_tolerates_a_sandbox_that_forbids_deleting_models(workspace):
    aws = workspace
    aws.deny_model_delete = True
    train.main(BILL)
    select_model.main()
    deploy.main(BILL)
    cleanup.main([])
    assert not aws.endpoints and len(aws.models) == 1
    model = [i for i in c.read_json(c.ledger_path()) if i["kind"] == "model"][0]
    assert model["retained"] and not model["deleted"]
