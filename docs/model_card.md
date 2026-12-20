# Model card

- **Version:** `v1-3e482c03`, recorded in `artifacts/manifest.json` with the checksums of the model, preprocessing
  and dataset.
- **Model:** XGBoost binary classifier trained by one SageMaker job (container `sagemaker-xgboost:3.0-5`,
  `ml.m5.large`). 150 rounds, depth 5, learning rate 0.1, row sampling 0.8, seed 42.
- **Input:** six readings, encoded as eight features (see [data_dictionary.md](../data_dictionary.md)).
- **Output:** class 1 (failure) when the score is at least 0.30, otherwise class 0, plus the model version. The score
  is an uncalibrated model output, not a probability.
- **Held-out results from the endpoint:** accuracy 0.985, failure precision 0.804, recall 0.725, F1 0.763. It missed 14 of
  51 failures and raised 9 false alarms in 1,449 normal records.
- **Use:** a teaching prototype that helps decide whether to inspect equipment. Not for safety decisions.
- **False alarm:** an unnecessary inspection. **Missed failure:** possible downtime or damage.
- **Training data:** 7,000 synthetic records, 237 of them failures.
- **Limits:** synthetic, related records split at random; few failures; never tested on real equipment; one model
  version with no monitoring or retraining.
