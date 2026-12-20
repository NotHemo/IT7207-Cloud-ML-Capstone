"""The only place raw readings are validated and turned into model features.

Training, validation, test and the client all call encode(), so the feature order
and the Type mapping cannot drift apart.
"""
import math

NUMERIC = {  # raw CSV field -> (model feature, unit)
    "Air temperature [K]": ("air_temperature_K", "kelvin"),
    "Process temperature [K]": ("process_temperature_K", "kelvin"),
    "Rotational speed [rpm]": ("rotational_speed_rpm", "rpm"),
    "Torque [Nm]": ("torque_Nm", "newton-metre"),
    "Tool wear [min]": ("tool_wear_min", "minute"),
}
TYPES = ["L", "M", "H"]
RAW_FIELDS = ["Type", *NUMERIC]
FEATURES = [f"Type_{t}" for t in TYPES] + [feature for feature, _ in NUMERIC.values()]
TARGET = "Machine failure"
EXCLUDED = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


class InvalidReading(ValueError):
    """A raw reading that must not be sent to the model."""


def validate(reading):
    """Return a clean copy of one raw reading or raise InvalidReading."""
    missing = [f for f in RAW_FIELDS if reading.get(f) is None or reading.get(f) == ""]
    if missing:
        raise InvalidReading(f"missing required field: {', '.join(missing)}")
    extra = [f for f in reading if f not in RAW_FIELDS]
    if extra:
        raise InvalidReading(f"unexpected field: {', '.join(extra)}")
    kind = str(reading["Type"]).strip().upper()
    if kind not in TYPES:
        raise InvalidReading(f"unsupported Type {reading['Type']!r}; expected one of L, M, H")
    clean = {"Type": kind}
    for field in NUMERIC:
        value = reading[field]
        try:
            if isinstance(value, bool):
                raise TypeError
            number = float(value)
        except (TypeError, ValueError):
            raise InvalidReading(f"{field} is not numeric: {value!r}") from None
        if not math.isfinite(number):
            raise InvalidReading(f"{field} is not finite: {value!r}")
        clean[field] = number
    return clean


def encode(reading):
    """Validate one raw reading and return floats in FEATURES order."""
    clean = validate(reading)
    return [float(clean["Type"] == t) for t in TYPES] + [clean[f] for f in NUMERIC]


def to_csv(rows):
    """Headerless CSV body, the format the SageMaker XGBoost container expects."""
    return "\n".join(",".join(repr(float(v)) for v in row) for row in rows) + "\n"


def fit_ranges(readings):
    """Learn min/max per numeric field. Call with TRAINING readings only."""
    return {f: [min(r[f] for r in readings), max(r[f] for r in readings)] for f in NUMERIC}


def range_warnings(reading, ranges):
    """Warn (do not reject) when a reading lies outside what the model was trained on."""
    clean = validate(reading)
    return [f"{f}={clean[f]} is outside the training range {lo} to {hi}"
            for f, (lo, hi) in ranges.items() if not lo <= clean[f] <= hi]


def schema(ranges):
    return {
        "raw_fields": RAW_FIELDS,
        "feature_order": FEATURES,
        "units": {field: unit for field, (_, unit) in NUMERIC.items()},
        "type_encoding": {t: [float(t == u) for u in TYPES] for t in TYPES},
        "scaling": "none: decision trees split on order, so rescaling would not change them",
        "training_ranges": ranges,
        "target": TARGET,
        "excluded_columns": EXCLUDED,
    }
