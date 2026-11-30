"""How accurate is the ARIMA + VAR average, 1 to 12 months ahead?

The website's main forecasts are a half-and-half average of two models
(combine_forecast.py). This script checks that average the same way
horizon_backtest.py checks ARIMA alone: go back to each of the last 48 months,
fit both models only on data that existed then, forecast 12 months ahead, and
score every forecast whose month has since been published.

Four forecasts are scored side by side for each series:
    naive    "no change": the value at the forecast origin, carried forward
    arima    ARIMA on the series' own past only
    var      the nine-input VAR from var_forecast.py
    average  half ARIMA, half VAR (what the website shows)

Series checked
    cpi        headline CPI inflation, % vs. a year ago (ARIMA(1, 0, 2))
    fed_funds  the Fed funds rate, % (ARIMA(p, 1, q), order chosen by AIC)

Both models use the same forecast origin: the last month in which every VAR
input has been published. Data are today's (revised) figures, not the
figures that were available at the time.

Output
    data/combined_backtest.csv  series, horizon, n, naive_mae, arima_mae, var_mae,
                                average_mae, average_rmse, naive_rmse,
                                average_vs_naive_pct, coverage_95
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA

from data_utils import load_level, load_yoy
from rates_forecast import fit_forecast, select_order
from var_forecast import MAX_LAGS, RATE_SERIES, load_inputs

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CPI_PATH = DATA_DIR / "cpi_data.csv"
EXTRA_PATH = DATA_DIR / "extra_series.csv"
OUTPUT_PATH = DATA_DIR / "combined_backtest.csv"

HORIZON = 12  # months ahead
N_ORIGINS = 48  # forecast origins (about four years)
ARIMA_WEIGHT = 0.5  # keep in sync with combine_forecast.py
CPI_ORDER = (1, 0, 2)  # keep in sync with arima_forecast.py
START = "1990-01-01"


def var_forecast(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Fit the VAR on data up to the origin; return a 12-month forecast per series."""
    lags = max(1, VAR(train).select_order(maxlags=MAX_LAGS).bic)
    fitted = VAR(train).fit(lags)
    mean, lower, upper = fitted.forecast_interval(train.to_numpy()[-lags:], steps=HORIZON, alpha=0.05)

    out = {}
    for i, name in enumerate(train.columns):
        frame = pd.DataFrame({"mean": mean[:, i], "lower": lower[:, i], "upper": upper[:, i]})
        if name in RATE_SERIES:  # same rule as var_forecast.py: rates stay at or above zero
            frame[["mean", "lower"]] = frame[["mean", "lower"]].clip(lower=0)
        out[name] = frame
    return out


def arima_forecast(series_name: str, history: pd.Series) -> pd.DataFrame:
    """12-month ARIMA forecast for one series, fit on data up to the origin."""
    if series_name == "cpi":
        frame = ARIMA(history, order=CPI_ORDER).fit().get_forecast(steps=HORIZON).summary_frame(alpha=0.05)
    else:
        frame = fit_forecast(history, select_order(history))
    return pd.DataFrame(
        {
            "mean": frame["mean"].to_numpy(),
            "lower": frame["mean_ci_lower"].to_numpy(),
            "upper": frame["mean_ci_upper"].to_numpy(),
        }
    )


def score(
    series_name: str,
    actual: pd.Series,
    origin: pd.Timestamp,
    arima: pd.DataFrame,
    var: pd.DataFrame,
) -> list[dict]:
    """One row per forecast whose target month has been published."""
    rows = []
    naive = actual.loc[origin]
    for step in range(HORIZON):
        target = origin + pd.DateOffset(months=step + 1)
        if target not in actual.index or pd.isna(actual.loc[target]):
            continue
        a, v = arima.iloc[step], var.iloc[step]
        w = ARIMA_WEIGHT
        rows.append(
            {
                "series": series_name,
                "origin": origin,
                "horizon": step + 1,
                "actual": actual.loc[target],
                "naive": naive,
                "arima": a["mean"],
                "var": v["mean"],
                "average": w * a["mean"] + (1 - w) * v["mean"],
                "lower": w * a["lower"] + (1 - w) * v["lower"],
                "upper": w * a["upper"] + (1 - w) * v["upper"],
            }
        )
    return rows


def summarise(records: list[dict]) -> pd.DataFrame:
    """Average error per series and horizon, for each of the four forecasts."""
    df = pd.DataFrame(records)
    for model in ["naive", "arima", "var", "average"]:
        df[f"{model}_abs"] = (df["actual"] - df[model]).abs()
        df[f"{model}_sq"] = (df["actual"] - df[model]) ** 2
    df["inside"] = (df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])

    g = df.groupby(["series", "horizon"])
    summary = pd.DataFrame(
        {
            "n": g.size(),
            "naive_mae": g["naive_abs"].mean(),
            "arima_mae": g["arima_abs"].mean(),
            "var_mae": g["var_abs"].mean(),
            "average_mae": g["average_abs"].mean(),
            "average_rmse": np.sqrt(g["average_sq"].mean()),
            "naive_rmse": np.sqrt(g["naive_sq"].mean()),
            "coverage_95": g["inside"].mean() * 100,
        }
    )
    # Negative = the average's error is that many % smaller than "no change".
    summary["average_vs_naive_pct"] = (summary["average_mae"] / summary["naive_mae"] - 1) * 100
    return summary.reset_index().round(4)


def run() -> None:
    warnings.filterwarnings("ignore")

    inputs = load_inputs("cpi", "core_pce")
    actuals = {
        "cpi": load_yoy(CPI_PATH),
        "fed_funds": load_level(EXTRA_PATH, "fed_funds", START),
    }
    if len(inputs) <= N_ORIGINS + 60:
        raise SystemExit("Not enough data for the combined backtest.")

    records: list[dict] = []
    for position in range(len(inputs) - N_ORIGINS, len(inputs)):
        train = inputs.iloc[:position]
        origin = train.index[-1]
        try:
            var = var_forecast(train)
        except Exception as error:  # one bad origin should not stop the whole check
            print(f"{origin:%Y-%m}: VAR failed ({error})")
            continue
        for name, actual in actuals.items():
            history = actual.loc[:origin].dropna()
            try:
                arima = arima_forecast(name, history)
            except Exception as error:
                print(f"{origin:%Y-%m} {name}: ARIMA failed ({error})")
                continue
            records.extend(score(name, actual, origin, arima, var[name]))

    if not records:
        raise SystemExit("No forecast could be scored.")

    summary = summarise(records)
    summary.to_csv(OUTPUT_PATH, index=False)
    print(summary.to_string(index=False))

    for name in actuals:
        row = summary[(summary["series"] == name) & (summary["horizon"] == HORIZON)]
        if len(row):
            pct = row["average_vs_naive_pct"].iloc[0]
            print(
                f"{name}, 12 months ahead: ARIMA + VAR average error is {abs(pct):.0f}% "
                f"{'lower' if pct < 0 else 'higher'} than 'no change'"
            )
    print(f"Saved {OUTPUT_PATH.name}")


if __name__ == "__main__":
    run()
