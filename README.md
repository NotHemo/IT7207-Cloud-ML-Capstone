# Equipment failure classifier on Amazon SageMaker

A technician enters six equipment readings and gets back a predicted class: 1 for failure, 0 for no failure.
Coursework prototype for IT7207 Cloud ML Fundamentals, Bahrain Polytechnic.

**Status:** trained, deployed, tested, recreated and cleaned up on AWS Academy (SageMaker, us-east-1) on
20 December 2026. Results below come from the deployed endpoint.

## How it works

```mermaid
flowchart LR
    A[UCI CSV<br/>checksum verified] --> B[Inspect and<br/>stratified split]
    B -->|train + validation| C[Amazon S3]
    C --> D[SageMaker training job<br/>XGBoost 3.0-5]
    D --> E[model.tar.gz]
    E --> F[Choose threshold<br/>validation data only]
    F --> G[Frozen package:<br/>model, preprocessing, threshold]
    G --> H[SageMaker model<br/>and endpoint]
    I[Six raw readings] --> J[Client: validate<br/>and encode]
    J --> H
    B -->|test features, no labels| H
    H --> K[Class, score,<br/>model version]
    K --> L[Evaluate, recreate,<br/>clean up]
```

| Service | Why |
| --- | --- |
| Amazon S3 | Holds training inputs and the saved model, where SageMaker can read them |
| SageMaker training job | Runs on a small CPU machine and stops billing when training ends |
| SageMaker real-time endpoint | Answers a technician in one request. Deleted straight after the demonstration |
| Batch Transform (`--mode batch`) | Fallback if endpoints are blocked. Suits scheduled scoring, not a person waiting |

## Set up

Tested with Python 3.13.14 (`requirements.txt`) and, on the SageMaker notebook, Python 3.10.20
(`requirements-notebook.txt`). Both use xgboost 3.0.5, the version inside the training container.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.prepare
python -m src.baseline
python -m pytest -q
```

`src.prepare` downloads the dataset, checks its SHA-256, and writes the splits, plots and example readings.
The tests rehearse the whole cloud workflow offline and cost nothing.

## Run on AWS

Supply credentials the usual AWS way, for example `~/.aws/credentials`. Never put them in this folder.

```powershell
python -m src.preflight --write-config --notebook MyNotebook --bucket <lab bucket>
python -m src.train --confirm-billable
python -m src.select_model
python -m src.deploy --confirm-billable
python -m src.client --type L --air 298.1 --process 308.6 --speed 1551 --torque 42.8 --wear 0
python -m src.run_cloud_tests
python -m src.evaluate
python -m src.recreate --confirm-billable
python -m src.cleanup
```

- `preflight` is read-only, apart from writing and reading back one small test file in the bucket. It writes
  `config.local.json`, which Git ignores; `config.example.json` shows the fields. `--notebook` reads the role from a
  notebook instance when IAM is closed, as in the AWS Academy sandbox.
- These commands were run from a terminal on the sandbox's SageMaker notebook instance, which supplies credentials.
- `train` runs one job, capped at 15 minutes, and downloads the model.
- `recreate` deletes the deployment, rebuilds it from `artifacts/model.tar.gz` and predicts again.
- `cleanup` deletes only what this project created. Add `--s3` after exporting to remove its S3 files too.
- **An endpoint bills until it is deleted.** Run `cleanup` before ending the lab.

## Results

All figures come from the files in `results/` and `artifacts/`.

**Training:** one SageMaker job, `ml.m5.large`, XGBoost container 3.0-5, 114 billable seconds. Saved model 77,490 bytes,
version `v1-3e482c03` (first 8 characters of the model file's SHA-256).

**One controlled change, on validation data only** (`results/validation_comparison.json`):

| Setting | Precision | Recall | F1 | Missed failures | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.000 | 0.000 | 0.000 | 51 | 0 |
| Threshold 0.50 | 0.829 | 0.667 | 0.739 | 17 | 7 |
| **Threshold 0.30 (selected)** | 0.776 | 0.745 | 0.760 | 13 | 11 |

**Held-out test set, scored by the deployed endpoint** (1,500 rows, `results/evaluation.json`):

| | Accuracy | Precision | Recall | F1 | TP | FN | FP | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deployed model | 0.985 | 0.804 | 0.725 | 0.763 | 37 | 14 | 9 | 1,440 |
| Majority baseline | 0.966 | 0.000 | 0.000 | 0.000 | 0 | 51 | 0 | 1,449 |

The baseline is 96.6% accurate and finds no failures, so accuracy alone is misleading here.

<img src="results/plot_confusion_matrix.png" alt="Confusion matrix for the deployed model: 1,440 true negatives, 9 false alarms, 14 missed failures, 37 true positives" width="420">

- **Cases:** 6 valid and 4 invalid readings all behaved as expected (`results/case_results.csv`). Invalid readings
  are rejected by the client before any AWS call.
- **Consistency:** all 1,500 cloud scores match the saved model loaded locally; the largest difference was 1.1e-16.
- **Timing:** median single request 13.0 ms over 20 requests (11.2 to 23.2 ms), measured from the notebook in the same
  region. The endpoint took about 212 s to start.
- **Recreation:** the endpoint was deleted, rebuilt from `artifacts/model.tar.gz` and gave identical classes.
- **Cleanup:** both endpoints and endpoint configurations were deleted. The sandbox role could not delete model
  definitions or S3 objects; ending the lab removed them.

A second session redeployed the same model from `notebooks/capstone_demo.ipynb`, which shows each step with its
output; its 1,500 test scores matched the first session exactly.

To check the evaluation locally: `python -m src.evaluate` (needs the data from `python -m src.prepare`).

## Limits

- The data is synthetic. Air temperature was generated as a random walk, so neighbouring records are related. A
  random split puts neighbours in different sets, which can make results look better than on real equipment.
- It classifies the current reading. It does not forecast failures or identify their cause.
- The score is an uncalibrated model output, not a probability.
- The prototype has no user accounts, monitoring or retraining.

## Credits

- Dataset: AI4I 2020 Predictive Maintenance Dataset (2020), UCI Machine Learning Repository,
  https://doi.org/10.24432/C5HS5C, CC BY 4.0.
