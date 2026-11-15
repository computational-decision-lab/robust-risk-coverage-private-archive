from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.shift_robust_selective_risk.run_adult_extension import (
    CATEGORICAL,
    NAMES,
    load_dataset,
    summarize,
)


def test_load_dataset_normalizes_missing_categories_and_validates_labels(tmp_path):
    row_a = ["39", "?", "77516", "Bachelors", "13", "Never-married", "Adm-clerical", "Not-in-family", "White", "Male", "2174", "0", "40", "United-States", "<=50K"]
    row_b = ["50", "Private", "12345", "HS-grad", "9", "Married-civ-spouse", "Craft-repair", "Husband", "Black", "Female", "0", "0", "40", "?", ">50K"]
    source = tmp_path / "adult.data"
    source.write_text(", ".join(row_a) + "\n" + ", ".join(row_b) + "\n", encoding="utf-8")

    frame = load_dataset(source, test=False)

    assert frame["target"].tolist() == [0, 1]
    assert pd.isna(frame.loc[0, "workclass"])
    assert pd.isna(frame.loc[1, "native_country"])
    assert all(frame[column].dtype == object for column in CATEGORICAL)


def test_load_dataset_rejects_unrecognized_income_label(tmp_path):
    row = ["39", "Private", "77516", "Bachelors", "13", "Never-married", "Adm-clerical", "Not-in-family", "White", "Male", "2174", "0", "40", "United-States", "unknown"]
    source = tmp_path / "adult.data"
    source.write_text(", ".join(row) + "\n", encoding="utf-8")

    try:
        load_dataset(source, test=False)
    except ValueError as exc:
        assert "Unexpected Adult income labels" in str(exc)
    else:
        raise AssertionError("unexpected income label must be rejected")


def test_no_certificate_retains_zero_coverage_and_undefined_selective_risk():
    result = summarize(np.array([-2.0, 0.5, 1.0]), np.array([0, 1, 0]), None, 0.1)

    assert result["threshold"] is None
    assert result["accepted"] == 0
    assert result["errors"] == 0
    assert result["coverage"] == 0.0
    assert result["selective_risk"] is None
    assert result["selective_risk_upper_simultaneous"] is None
