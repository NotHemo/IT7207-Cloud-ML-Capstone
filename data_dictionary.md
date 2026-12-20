# Data dictionary

Source: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
https://doi.org/10.24432/C5HS5C, CC BY 4.0. 10,000 synthetic records.
SHA-256 of `ai4i2020.csv`: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`

## Inputs the client accepts

| Raw field | Type and unit | Model feature |
| --- | --- | --- |
| `Type` | Category: L, M or H (product quality variant) | `Type_L`, `Type_M`, `Type_H` (one-hot) |
| `Air temperature [K]` | Finite number, kelvin | `air_temperature_K` |
| `Process temperature [K]` | Finite number, kelvin | `process_temperature_K` |
| `Rotational speed [rpm]` | Finite number, rpm | `rotational_speed_rpm` |
| `Torque [Nm]` | Finite number, newton-metres | `torque_Nm` |
| `Tool wear [min]` | Finite number, minutes | `tool_wear_min` |

The features are sent in this order. `artifacts/preprocessing.json` stores the order, units, encoding and the
training ranges. `Type` is trimmed and upper-cased. Numbers typed as text are accepted. A reading outside the
training range gets a warning and is still scored.

## Target

`Machine failure`: 1 = failure, 0 = no failure, for that record. It does not predict a future failure.

## Columns left out

| Column | Reason |
| --- | --- |
| `UDI`, `Product ID` | Identifiers |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure modes that define the target, so they would give away the answer |

## Splits

Stratified 70/15/15 with seed 42. `results/split_manifest.csv` lists every row's split.

| Split | Rows | No failure (0) | Failure (1) |
| --- | ---: | ---: | ---: |
| Training | 7,000 | 6,763 | 237 |
| Validation | 1,500 | 1,449 | 51 |
| Test | 1,500 | 1,449 | 51 |

## Label oddities

The source says a record is a failure when any failure mode is set. In the file, 9 records are labelled failure
with no mode set, and 18 are labelled no failure with a mode set. They are kept as supplied, because
`Machine failure` is the required target.
