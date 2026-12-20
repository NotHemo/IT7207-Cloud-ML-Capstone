import csv

import pytest

from src import common as c
from src import preprocessing as p
from src.deploy import parse_scores
from src.evaluate import metrics

GOOD = {"Type": "M", "Air temperature [K]": 298.1, "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551, "Torque [Nm]": 42.8, "Tool wear [min]": 0}


def test_feature_order_is_fixed():
    assert p.FEATURES == ["Type_L", "Type_M", "Type_H", "air_temperature_K", "process_temperature_K",
                          "rotational_speed_rpm", "torque_Nm", "tool_wear_min"]
    assert p.encode(GOOD) == [0, 1, 0, 298.1, 308.6, 1551, 42.8, 0]


def test_field_order_in_the_reading_does_not_matter():
    assert p.encode(dict(reversed(GOOD.items()))) == p.encode(GOOD)


def test_numbers_typed_as_text_are_accepted():
    assert p.encode({k: str(v) for k, v in GOOD.items()}) == p.encode(GOOD)


@pytest.mark.parametrize("change, message", [
    ({"Torque [Nm]": None}, "missing"), ({"Torque [Nm]": ""}, "missing"),
    ({"Type": "X"}, "unsupported Type"), ({"Rotational speed [rpm]": "abc"}, "not numeric"),
    ({"Tool wear [min]": True}, "not numeric"), ({"Air temperature [K]": float("inf")}, "not finite"),
    ({"Air temperature [K]": "nan"}, "not finite"), ({"TWF": 1}, "unexpected field"),
    ({"Machine failure": 1}, "unexpected field"),
])
def test_bad_readings_are_rejected(change, message):
    with pytest.raises(p.InvalidReading, match=message):
        p.encode({**GOOD, **change})


def test_excluded_columns_never_become_features():
    assert not set(p.EXCLUDED + [p.TARGET]) & set(p.RAW_FIELDS + p.FEATURES)


def test_celsius_by_mistake_gives_a_warning():
    ranges = p.fit_ranges([p.validate(GOOD), {**p.validate(GOOD), "Air temperature [K]": 304.0}])
    assert p.range_warnings(GOOD, ranges) == []
    assert "Air temperature" in p.range_warnings({**GOOD, "Air temperature [K]": 25}, ranges)[0]


def test_container_will_detect_comma_as_delimiter():
    # The SageMaker XGBoost container sniffs the delimiter from the first 512 characters.
    line = p.to_csv([p.encode(GOOD)]).strip()
    assert csv.Sniffer().sniff(line[:512]).delimiter == ","


def test_metrics_by_hand():
    m = metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (2, 1, 1, 4)
    assert m["precision"] == m["recall"] == m["f1"] == 0.6667 and m["accuracy"] == 0.75


def test_scores_parse_from_either_layout_and_count_is_checked():
    assert parse_scores("0.1\n0.2\n", 2) == parse_scores("0.1,0.2", 2) == [0.1, 0.2]
    with pytest.raises(RuntimeError, match="expected 3"):
        parse_scores("0.1,0.2", 3)


def test_public_results_refuse_account_details():
    with pytest.raises(ValueError):
        c.public_result("x.json", {"role": "arn:aws:iam::123456789012:role/LabRole"})
