import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from combined_backtest import score, summarise


def test_score_averages_both_models_and_skips_unpublished_months():
    idx = pd.date_range("2024-01-01", periods=3, freq="MS")
    actual = pd.Series([3.0, 3.2, 3.6], index=idx)
    arima = pd.DataFrame({"mean": [3.1] * 12, "lower": [2.0] * 12, "upper": [4.0] * 12})
    var = pd.DataFrame({"mean": [3.5] * 12, "lower": [3.0] * 12, "upper": [3.4] * 12})

    rows = score("cpi", actual, idx[0], arima, var)

    assert [r["horizon"] for r in rows] == [1, 2]  # months 3-12 are not published yet
    assert rows[0]["naive"] == 3.0  # "no change" from the origin
    assert rows[0]["average"] == pytest.approx(3.3)
    assert rows[0]["lower"] == pytest.approx(2.5)
    assert rows[0]["upper"] == pytest.approx(3.7)


def test_summarise_compares_average_with_no_change():
    records = [
        {"series": "cpi", "horizon": 1, "actual": 3.0, "naive": 2.0, "arima": 2.5, "var": 3.5,
         "average": 3.0, "lower": 2.5, "upper": 3.5},
        {"series": "cpi", "horizon": 1, "actual": 4.0, "naive": 3.0, "arima": 3.0, "var": 4.0,
         "average": 3.5, "lower": 3.6, "upper": 3.9},
    ]  # fmt: skip

    row = summarise(records).iloc[0]

    assert row["naive_mae"] == pytest.approx(1.0)
    assert row["average_mae"] == pytest.approx(0.25)
    assert row["average_vs_naive_pct"] == pytest.approx(-75.0)
    assert row["coverage_95"] == pytest.approx(50.0)
